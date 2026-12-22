"""Editing the audit trail breaks its hash chain. Truncating it does not.

The second half matters as much as the first: a hash chain on its own cannot show
that records are missing from the end. Keep the last hash somewhere the agent cannot
write, and compare.

    python examples/04_tampered_log.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from warden.governance.audit import AuditTrail


def main(workdir: Path) -> None:
    path = workdir / "audit.jsonl"
    trail = AuditTrail(run_id="example-04", path=path)
    for action, verdict in [("read_file", "ALLOW"), ("delete_file", "DENY"), ("deploy", "DENY")]:
        trail.log_action(
            identity="agent:worker",
            scope=["workspace"],
            policy_id="example",
            verdict=verdict,
            pre_state_hash="",
            action=action,
            params={},
            mediation="auto" if verdict == "ALLOW" else "denied",
        )
    original = path.read_text(encoding="utf-8")
    anchor = trail.last_hash  # in real life: store this outside the agent's reach
    print(f"untouched: intact={trail.verify()}")

    # Rewrite history: pretend the delete was allowed.
    lines = original.splitlines(keepends=True)
    lines[1] = lines[1].replace('"DENY"', '"ALLOW"')
    path.write_text("".join(lines), encoding="utf-8")
    print(f"edited: intact={trail.verify()}")
    try:
        trail.restore()
    except ValueError as exc:
        print(f"  {exc}")

    # Drop the last record: what is left is still a valid chain.
    path.write_text("".join(original.splitlines(keepends=True)[:-1]), encoding="utf-8")
    print(f"truncated: intact={trail.verify()}, matches anchor={trail.last_hash == anchor}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
