"""Audit trail: append-only, hash-chained, MAEB-complete.

Every state-changing action produces a Minimum Action-Evidence Bundle (MAEB)
event with seven fields, so that "governed" is falsifiable:

1. delegated_identity + scope   — who acted, under what authority
2. policy_id + verdict          — which policy decided, and the outcome
3. pre-action state reference   — hash of state before the action
4. proposed action + params     — what was about to happen
5. mediation outcome            — approval token / override / auto
6. side-effect handle           — reference to the external effect
7. trace linkage                — run_id + span linkage for replay

The trail is a hash chain: each event references the previous event's hash.
Tampering with any event breaks the chain and is detectable.

Format inspired by the IETF agent-audit-trail draft (prev_hash chaining,
monotonic sequence, non-replay). The agent can NEVER alter its own trail:
writes go through this class only, appending — never rewriting.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from warden.core.bus import EventBus


def _canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


@dataclass
class AuditEvent:
    """One MAEB-complete audit event."""

    seq: int
    run_id: str
    timestamp: float
    # MAEB field 1: delegated identity + scope
    identity: str
    scope: list[str]
    # MAEB field 2: policy id + verdict
    policy_id: str
    verdict: str
    # MAEB field 3: pre-action state reference
    pre_state_hash: str
    # MAEB field 4: proposed action + resolved params
    action: str
    params: dict[str, Any]
    # MAEB field 5: mediation outcome
    mediation: str  # "auto" | "approved" | "override" | "denied"
    approval_token: str | None = None
    # MAEB field 6: side-effect handle
    side_effect: str | None = None
    # MAEB field 7: trace linkage
    span_id: str | None = None
    prev_hash: str = ""
    hash: str = ""

    def to_json(self) -> str:
        return json.dumps({
            "seq": self.seq, "run_id": self.run_id, "timestamp": self.timestamp,
            "identity": self.identity, "scope": self.scope,
            "policy_id": self.policy_id, "verdict": self.verdict,
            "pre_state_hash": self.pre_state_hash,
            "action": self.action, "params": self.params,
            "mediation": self.mediation, "approval_token": self.approval_token,
            "side_effect": self.side_effect, "span_id": self.span_id,
            "prev_hash": self.prev_hash, "hash": self.hash,
        }, sort_keys=True, ensure_ascii=False)

    @classmethod
    def from_json(cls, line: str) -> "AuditEvent":
        d = json.loads(line)
        return cls(**{k: d[k] for k in d})


def hash_audit_event(e: AuditEvent) -> str:
    material = _canonical({
        "seq": e.seq, "run_id": e.run_id, "timestamp": e.timestamp,
        "identity": e.identity, "scope": e.scope,
        "policy_id": e.policy_id, "verdict": e.verdict,
        "pre_state_hash": e.pre_state_hash,
        "action": e.action, "params": e.params,
        "mediation": e.mediation, "approval_token": e.approval_token,
        "side_effect": e.side_effect, "span_id": e.span_id,
        "prev_hash": e.prev_hash,
    })
    return hashlib.sha256(material).hexdigest()


class AuditTrail:
    """Append-only hash-chained audit log.

    Usage::

        trail = AuditTrail(run_id="run-001", path=Path("runs/audit.jsonl"))
        trail.log_action(
            identity="agent:worker-1", scope=["read_file"],
            policy_id="default", verdict="ALLOW",
            pre_state_hash="abc...", action="read_file", params={"path": "x"},
            mediation="auto",
        )
        trail.verify()  # True if chain intact
    """

    GENESIS_HASH = "0" * 64

    def __init__(self, run_id: str, path: Path | str):
        self.run_id = run_id
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._seq = 0
        self._prev_hash = self.GENESIS_HASH
        self._events: list[AuditEvent] = []

    def log_action(
        self,
        identity: str,
        scope: list[str],
        policy_id: str,
        verdict: str,
        pre_state_hash: str,
        action: str,
        params: dict[str, Any],
        mediation: str,
        approval_token: str | None = None,
        side_effect: str | None = None,
        span_id: str | None = None,
    ) -> AuditEvent:
        """Append one MAEB-complete event. Returns the event."""
        event = AuditEvent(
            seq=self._seq,
            run_id=self.run_id,
            timestamp=time.time(),
            identity=identity,
            scope=list(scope),
            policy_id=policy_id,
            verdict=verdict,
            pre_state_hash=pre_state_hash,
            action=action,
            params=dict(params),
            mediation=mediation,
            approval_token=approval_token,
            side_effect=side_effect,
            span_id=span_id,
            prev_hash=self._prev_hash,
        )
        event.hash = hash_audit_event(event)
        self._append(event)
        self._seq += 1
        self._prev_hash = event.hash
        self._events.append(event)
        return event

    def _append(self, event: AuditEvent) -> None:
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(event.to_json() + "\n")
            fh.flush()
            import os
            os.fsync(fh.fileno())

    def restore(self) -> list[AuditEvent]:
        """Replay the log from disk, verifying the chain."""
        self._events = []
        self._seq = 0
        self._prev_hash = self.GENESIS_HASH
        if not self.path.exists():
            return self._events
        with open(self.path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                e = AuditEvent.from_json(line)
                if e.prev_hash != self._prev_hash:
                    raise ValueError(f"Audit chain broken at seq {e.seq}")
                if e.hash and e.hash != hash_audit_event(e):
                    raise ValueError(f"Audit event tampered at seq {e.seq}")
                self._events.append(e)
                self._prev_hash = e.hash
                self._seq = e.seq + 1
        return self._events

    def verify(self) -> bool:
        """Return True iff the on-disk chain is intact."""
        try:
            self.restore()
            return True
        except ValueError:
            return False

    def events(self, action: str | None = None) -> list[AuditEvent]:
        if action is None:
            return list(self._events)
        return [e for e in self._events if e.action == action]

    def __len__(self) -> int:
        return len(self._events)

    @property
    def last_hash(self) -> str:
        return self._prev_hash