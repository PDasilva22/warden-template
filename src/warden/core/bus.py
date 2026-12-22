"""Event bus: the single source of truth for a governed run.

Every event is appended to an on-disk JSONL log with fsync, forming a
hash chain (each event references the hash of its predecessor). Governance
components (policy, budget, audit, observability) are *consumers* of this
bus — they never mutate state directly. The agent emits intentions; the
bus records them; projections are derived by replay.

Design notes (distilled from ESAA / ActiveGraph / IETF audit-trail draft):
- The log is the truth, not RAM. State is restored from disk on boot.
- Hash chaining makes tampering evident: changing any event breaks the chain.
- Producers never alter history; "done" is immutable.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator


def _canonical(obj: object) -> bytes:
    """Deterministic JSON serialization (sorted keys, UTF-8, no spaces).

    Canonicalization is what makes the hash chain verifiable across runs
    and processes: the same logical event always produces the same bytes.
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def hash_event(event: "Event") -> str:
    """SHA-256 hash of an event's canonical payload chain."""
    material = _canonical({
        "run_id": event.run_id,
        "seq": event.seq,
        "actor": event.actor,
        "type": event.type,
        "payload": event.payload,
        "prev_hash": event.prev_hash,
        "timestamp": event.timestamp,
    })
    return hashlib.sha256(material).hexdigest()


@dataclass
class Event:
    """A single immutable event in the run log.

    Attributes mirror the MAEB minimum evidence bundle (identity, policy
    reference, action, outcome) so that every event is auditable by itself.
    """

    run_id: str
    seq: int
    actor: str
    type: str
    payload: dict
    prev_hash: str
    timestamp: float
    hash: str = field(default="", compare=False)

    def __post_init__(self) -> None:
        if not self.hash:
            self.hash = hash_event(self)

    def to_json(self) -> str:
        return json.dumps({
            "run_id": self.run_id,
            "seq": self.seq,
            "actor": self.actor,
            "type": self.type,
            "payload": self.payload,
            "prev_hash": self.prev_hash,
            "timestamp": self.timestamp,
            "hash": self.hash,
        }, sort_keys=True, ensure_ascii=False)

    @classmethod
    def from_json(cls, line: str) -> "Event":
        data = json.loads(line)
        return cls(
            run_id=data["run_id"],
            seq=data["seq"],
            actor=data["actor"],
            type=data["type"],
            payload=data["payload"],
            prev_hash=data["prev_hash"],
            timestamp=data["timestamp"],
            hash=data.get("hash", ""),
        )


class EventBus:
    """Append-only event bus with hash chaining and pub/sub.

    Usage::

        bus = EventBus(run_id="run-001", path=Path("runs/run-001.jsonl"))
        bus.subscribe("llm.call", my_handler)
        bus.publish(actor="agent", type="run.init", payload={...})
        events = bus.restore()  # rebuild state after a crash
    """

    GENESIS_HASH = "0" * 64

    def __init__(self, run_id: str, path: Path | str, max_bytes: int | None = None):
        self.run_id = run_id
        self.path = Path(path)
        self.max_bytes = max_bytes
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._seq = 0
        self._prev_hash = self.GENESIS_HASH
        self._subscribers: dict[str, list[Callable[[Event], None]]] = {}
        self._events: list[Event] = []

    # -- publishing -----------------------------------------------------

    def publish(self, actor: str, type: str, payload: dict | None = None) -> Event:
        """Append a new event to the log and notify subscribers.

        The event is fsync'd to disk before the method returns: the disk is
        the truth. If the process crashes right after, the event is durable.
        """
        event = Event(
            run_id=self.run_id,
            seq=self._seq,
            actor=actor,
            type=type,
            payload=payload or {},
            prev_hash=self._prev_hash,
            timestamp=time.time(),
        )
        self._append(event)
        self._seq += 1
        self._prev_hash = event.hash
        self._events.append(event)
        self._notify(event)
        return event

    def _append(self, event: Event) -> None:
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(event.to_json() + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        if self.max_bytes is not None and self.path.stat().st_size > self.max_bytes:
            self._rotate()

    def _rotate(self) -> None:
        """Cut the log into a new segment when it exceeds max_bytes.

        The timestamp in the name is bumped past the previous segment's, so two
        rotations within the same second never overwrite each other.
        """
        ts = int(time.time())
        previous = self._rotated_segments()
        if previous:
            ts = max(ts, previous[-1][0] + 1)
        rotated = self.path.with_suffix(f".{ts}.jsonl")
        self.path.rename(rotated)
        # Start a fresh segment; the chain continues from the last hash.
        self.path.touch()

    def _rotated_segments(self) -> list[tuple[int, Path]]:
        """Rotated segments of this log as (timestamp, path), oldest first."""
        pattern = re.compile(re.escape(self.path.stem) + r"\.(\d+)\.jsonl")
        found = []
        for candidate in self.path.parent.iterdir():
            match = pattern.fullmatch(candidate.name)
            if match:
                found.append((int(match.group(1)), candidate))
        return sorted(found)

    def _read_lines(self) -> Iterator[str]:
        """Every line of the log: rotated segments first, then the live file."""
        for path in [*(p for _, p in self._rotated_segments()), self.path]:
            if path.exists():
                with open(path, encoding="utf-8") as fh:
                    yield from fh

    def _notify(self, event: Event) -> None:
        for handler in self._subscribers.get(event.type, []):
            handler(event)
        for handler in self._subscribers.get("*", []):
            handler(event)

    # -- subscribing ----------------------------------------------------

    def subscribe(self, event_type: str, handler: Callable[[Event], None]) -> None:
        """Register a handler for a specific event type, or '*' for all."""
        self._subscribers.setdefault(event_type, []).append(handler)

    # -- reading / restoring -------------------------------------------

    def restore(self) -> list[Event]:
        """Rebuild in-memory state from the on-disk log.

        Verifies the hash chain as it replays; raises if tampering is
        detected. This is the 'time-travel debugging' entry point: replay
        from event zero reconstructs the read-model.
        """
        self._events = []
        self._seq = 0
        self._prev_hash = self.GENESIS_HASH
        for line in self._read_lines():
            line = line.strip()
            if not line:
                continue
            event = Event.from_json(line)
            # Chain verification: prev_hash must match the last event.
            if event.prev_hash != self._prev_hash:
                raise ValueError(
                    f"Hash chain broken at seq {event.seq}: "
                    f"expected prev_hash {self._prev_hash}, got {event.prev_hash}"
                )
            # Hash self-consistency.
            if event.hash and event.hash != hash_event(event):
                raise ValueError(f"Event payload tampered at seq {event.seq}")
            self._events.append(event)
            self._prev_hash = event.hash
            self._seq = event.seq + 1
        return self._events

    def events(self, type: str | None = None) -> list[Event]:
        """Return in-memory events, optionally filtered by type."""
        if type is None:
            return list(self._events)
        return [e for e in self._events if e.type == type]

    def __iter__(self) -> Iterator[Event]:
        return iter(self._events)

    def __len__(self) -> int:
        return len(self._events)

    @property
    def last_hash(self) -> str:
        return self._prev_hash

    def verify_chain(self) -> bool:
        """Re-verify the entire on-disk chain. Returns False if tampered."""
        try:
            self.restore()
            return True
        except ValueError:
            return False