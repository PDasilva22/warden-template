"""Non-blocking HOTL (human-over-the-loop) inbox with exactly-once effects.

Flow: ``post`` → ``drain`` (marks EN_PROCESO) → process → ``confirm``
(marks APLICADO). Nothing blocks: ``drain`` returns whatever there is.

The state names are Spanish and part of the on-disk format: PENDIENTE
(pending), EN_PROCESO (in progress), APLICADO (applied), IN_DOUBT.

Durability follows the bus philosophy: append-only JSONL log with fsync;
every state change appends a record and replay keeps the last record per id.
*Exactly-once* effects are achieved with a separate ``EffectLog``:

- The processor executes the effect and records it in the EffectLog.
- If the process crashes between executing and ``confirm``, ``recover()``
  sees the recorded effect and marks the signal APLICADO without re-running.
- If it crashes before recording, the signal is left IN_DOUBT: whether the
  effect happened is unknown, and it is surfaced for a human/agent decision.

Ideas distilled from industry patterns (transactional outbox, payment-gateway
idempotency keys, two-phase commit) — 100% original code.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any


class SignalError(Exception):
    """Generic signal inbox error."""


class InvalidTransitionError(SignalError):
    """The requested state transition is not allowed."""


class SignalState(str, Enum):
    """Lifecycle states of a HOTL signal."""

    PENDIENTE = "pendiente"
    EN_PROCESO = "en_proceso"
    APLICADO = "aplicado"
    IN_DOUBT = "in_doubt"


@dataclass
class Signal:
    """A persistable HOTL signal.

    Attributes:
        id: unique identifier (uuid4 hex).
        sender: who emitted the signal (user, agent, tool).
        payload: free-form signal data.
        state: current lifecycle state.
        timestamp: epoch of the last recorded state change.
    """

    id: str
    sender: str
    payload: dict[str, Any]
    state: SignalState
    timestamp: float

    def to_json(self) -> str:
        return json.dumps(
            {
                "id": self.id,
                "sender": self.sender,
                "payload": self.payload,
                "state": self.state.value,
                "timestamp": self.timestamp,
            },
            sort_keys=True,
            ensure_ascii=False,
        )

    @classmethod
    def from_json(cls, line: str) -> "Signal":
        data = json.loads(line)
        return cls(
            id=data["id"],
            sender=data["sender"],
            payload=data.get("payload", {}),
            state=SignalState(data["state"]),
            timestamp=data.get("timestamp", 0.0),
        )


class EffectLog:
    """Append-only log of effects already executed (idempotency keys).

    ``record(key)`` returns ``False`` if the key was already recorded: a
    retry after a crash never duplicates the effect.
    """

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._keys: set[str] = set()
        self._restore()

    def _restore(self) -> None:
        if not self.path.exists():
            return
        with open(self.path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    self._keys.add(rec["key"])
                except (json.JSONDecodeError, KeyError):
                    continue  # corrupt line: the log is append-only, skip it

    def has(self, key: str) -> bool:
        """``True`` if the effect with this key was already recorded."""
        return key in self._keys

    def record(self, key: str) -> bool:
        """Record the effect. ``False`` if it was already there (duplicate avoided)."""
        if key in self._keys:
            return False
        rec = {"key": key, "timestamp": time.time()}
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        self._keys.add(key)
        return True

    def keys(self) -> set[str]:
        """Copy of the set of recorded keys."""
        return set(self._keys)


class SignalInbox:
    """Non-blocking HOTL inbox with exactly-once effects via EffectLog.

    Usage::

        inbox = SignalInbox(path=Path("runs/run-001/signals.jsonl"))
        sig = inbox.post(sender="user", payload={"action": "deploy"})
        batch = inbox.drain()          # marks EN_PROCESO, does not block
        ...process each signal...
        inbox.confirm(sig.id)          # marks APLICADO + records the effect
        # after a crash:
        inbox.recover()                # reconciles EN_PROCESO vs EffectLog
        inbox.in_doubt()               # signals whose effect is unknown
    """

    def __init__(self, path: Path | str, effect_log_path: Path | str | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if effect_log_path is None:
            effect_log_path = self.path.with_name(self.path.stem + ".effects.jsonl")
        self.effects = EffectLog(effect_log_path)
        self._signals: dict[str, Signal] = {}
        self._order: list[str] = []
        self._restore()

    # -- persistencia ----------------------------------------------------

    def _restore(self) -> None:
        """Rebuild the state by replaying the log (last record wins)."""
        if not self.path.exists():
            return
        with open(self.path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    sig = Signal.from_json(line)
                except (json.JSONDecodeError, KeyError, ValueError):
                    continue  # corrupt line: skipped, the log is still the truth
                if sig.id not in self._signals:
                    self._order.append(sig.id)
                self._signals[sig.id] = sig

    def _append(self, sig: Signal) -> None:
        """Append a state record to the log, with fsync before returning."""
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(sig.to_json() + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        self._signals[sig.id] = sig

    # -- public API ------------------------------------------------------

    def post(self, sender: str, payload: dict[str, Any] | None = None) -> Signal:
        """Create and persist a signal in the PENDIENTE state."""
        sig = Signal(
            id=uuid.uuid4().hex,
            sender=sender,
            payload=payload or {},
            state=SignalState.PENDIENTE,
            timestamp=time.time(),
        )
        self._order.append(sig.id)
        self._append(sig)
        return sig

    def drain(self) -> list[Signal]:
        """Return every PENDIENTE signal and mark it EN_PROCESO.

        Non-blocking: if there is nothing, it returns ``[]`` immediately.
        """
        out: list[Signal] = []
        for sid in self._order:
            sig = self._signals[sid]
            if sig.state == SignalState.PENDIENTE:
                sig.state = SignalState.EN_PROCESO
                self._append(sig)
                out.append(sig)
        return out

    def confirm(self, signal_id: str) -> Signal:
        """Mark the signal APLICADO with an exactly-once guarantee.

        Records the effect in the EffectLog *before* materializing the
        APLICADO state: if the process crashes in between, ``recover()``
        reconciles without re-running. Idempotent: confirming twice does not
        duplicate the effect.
        """
        sig = self._signals.get(signal_id)
        if sig is None:
            raise SignalError(f"unknown signal: {signal_id}")
        if sig.state == SignalState.APLICADO:
            return sig  # idempotent
        if sig.state not in (SignalState.EN_PROCESO, SignalState.IN_DOUBT):
            raise InvalidTransitionError(
                f"cannot confirm a signal in state {sig.state.value}"
            )
        self.effects.record(signal_id)
        sig.state = SignalState.APLICADO
        self._append(sig)
        return sig

    def recover(self) -> list[Signal]:
        """Reconcile EN_PROCESO signals against the EffectLog (post-crash).

        - Effect recorded → APLICADO (it already happened; do not re-run).
        - Effect not recorded → IN_DOUBT (whether it happened is unknown; it
          is surfaced for a human/agent decision via ``in_doubt()``).
        """
        moved: list[Signal] = []
        for sid in self._order:
            sig = self._signals[sid]
            if sig.state != SignalState.EN_PROCESO:
                continue
            if self.effects.has(sid):
                sig.state = SignalState.APLICADO
            else:
                sig.state = SignalState.IN_DOUBT
            self._append(sig)
            moved.append(sig)
        return moved

    def in_doubt(self) -> list[Signal]:
        """Signals whose effect is unknown (they need human judgement)."""
        return [
            self._signals[sid]
            for sid in self._order
            if self._signals[sid].state == SignalState.IN_DOUBT
        ]

    def pending(self) -> list[Signal]:
        """Signals waiting to be drained."""
        return [
            self._signals[sid]
            for sid in self._order
            if self._signals[sid].state == SignalState.PENDIENTE
        ]

    def get(self, signal_id: str) -> Signal | None:
        """Look up a signal by id (``None`` if it does not exist)."""
        return self._signals.get(signal_id)

    def all(self) -> list[Signal]:
        """Every signal, in order of publication."""
        return [self._signals[sid] for sid in self._order]