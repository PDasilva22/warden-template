"""Default-deny sandbox: three enforcement axes with typed violations.

HONEST DECLARATION: this module is NOT a security boundary against
hostile code. NO es una frontera de seguridad: a determined agent running
arbitrary Python can bypass any in-process check. What this DOES provide
is governance-grade *enforcement with evidence*: every operation is
checked against an explicit policy, and every denial is recorded as a
typed, auditable violation event. For real isolation you need OS-level
mechanisms (containers, seccomp, VMs); this module is the policy layer
that runs inside them, and it is honest about being that — nothing more.

Three axes (default-deny: anything not explicitly allowed is denied):
1. NETWORK  — egress only when policy.network is True.
2. FILESYSTEM — reads/writes only under allowlisted paths; deny_paths
   override the allowlist (deny wins, always).
3. PROCESSES/TOOLS — a hard cap on spawned tool executions, optionally
   restricted to an explicit tool allowlist.

Violations carry a reason code (DENY_LIST: explicitly denied;
NOT_ALLOWED: not on the allowlist) and an axis, and are written to the
audit trail as SANDBOX_VIOLATION events when a trail is attached.

Design notes:
- The runner executes a callable command with a SandboxGuard; the guard
  is the ONLY way the command touches the world.
- Fail-closed: unknown action types and unlisted tools are denied.
- Pure stdlib.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from warden.governance.audit import AuditTrail


class ViolationAxis(str, Enum):
    READ = "READ"
    WRITE = "WRITE"
    NETWORK = "NETWORK"
    TOOL = "TOOL"


class ViolationReason(str, Enum):
    DENY_LIST = "DENY_LIST"      # explicitly denied (deny list / cap / no network)
    NOT_ALLOWED = "NOT_ALLOWED"  # not on the allowlist (default-deny)


@dataclass
class SandboxViolation:
    """One typed denial: which axis, which reason, what happened."""

    reason: ViolationReason
    axis: ViolationAxis
    detail: str
    timestamp: float = field(default_factory=time.time)


@dataclass
class SandboxPolicy:
    """Explicit, default-deny policy. Empty fields mean deny everything.

    network:    egress allowed at all?
    filesystem: allowlisted path prefixes (directories or files).
    processes:  max tool executions for the whole run (0 = none).
    deny_paths: paths that are denied EVEN IF allowlisted (deny wins).
    allowed_tools: explicit tool allowlist; None = any tool (within cap).
    """

    network: bool = False
    filesystem: set[str] = field(default_factory=set)
    processes: int = 0
    deny_paths: set[str] = field(default_factory=set)
    allowed_tools: set[str] | None = None


@dataclass
class SandboxResult:
    """Outcome of one sandboxed run: ok iff zero violations."""

    ok: bool
    output: object = None
    violations: list[SandboxViolation] = field(default_factory=list)


def _path_matches(path: str, entry: str) -> bool:
    """True if path IS entry or lives under entry (directory prefix)."""
    if path == entry:
        return True
    return path.startswith(entry.rstrip("/") + "/")


def _path_allowed(path: str, policy: SandboxPolicy) -> tuple[bool, bool]:
    """Return (denied_by_list, allowed_by_listlist).

    denied_by_list wins over allowed: a denylisted path is DENY_LIST even
    if it also sits under an allowlisted prefix.
    """
    denied = any(_path_matches(path, d) for d in policy.deny_paths)
    allowed = any(_path_matches(path, a) for a in policy.filesystem)
    return denied, allowed


class SandboxGuard:
    """The only interface a sandboxed command gets to the outside world.

    Every method checks the policy first; denials are recorded (typed)
    and the operation is refused. The command sees a bool/None, never
    an exception for policy denials — denials are data, for the audit.
    """

    def __init__(self, policy: SandboxPolicy):
        self.policy = policy
        self.violations: list[SandboxViolation] = []
        self.processes_used = 0

    # -- filesystem axis ------------------------------------------------

    def read(self, path: str) -> str | None:
        denied, allowed = _path_allowed(path, self.policy)
        if denied:
            self.violations.append(SandboxViolation(
                reason=ViolationReason.DENY_LIST,
                axis=ViolationAxis.READ,
                detail=f"read denied by deny list: {path}",
            ))
            return None
        if not allowed:
            self.violations.append(SandboxViolation(
                reason=ViolationReason.NOT_ALLOWED,
                axis=ViolationAxis.READ,
                detail=f"read not in allowlist: {path}",
            ))
            return None
        try:
            return Path(path).read_text(encoding="utf-8")
        except OSError:
            return None  # allowed but absent: not a policy violation

    def write(self, path: str, content: str) -> bool:
        denied, allowed = _path_allowed(path, self.policy)
        if denied:
            self.violations.append(SandboxViolation(
                reason=ViolationReason.DENY_LIST,
                axis=ViolationAxis.WRITE,
                detail=f"write denied by deny list: {path}",
            ))
            return False
        if not allowed:
            self.violations.append(SandboxViolation(
                reason=ViolationReason.NOT_ALLOWED,
                axis=ViolationAxis.WRITE,
                detail=f"write not in allowlist: {path}",
            ))
            return False
        try:
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            return True
        except OSError:
            return False

    # -- network axis ---------------------------------------------------

    def network(self, host: str) -> bool:
        if not self.policy.network:
            self.violations.append(SandboxViolation(
                reason=ViolationReason.DENY_LIST,
                axis=ViolationAxis.NETWORK,
                detail=f"network egress denied by policy: {host}",
            ))
            return False
        # Policy allows egress; actual connection is the caller's job.
        return True

    # -- tool/process axis -----------------------------------------------

    def tool(self, name: str) -> bool:
        if self.policy.allowed_tools is not None and name not in self.policy.allowed_tools:
            self.violations.append(SandboxViolation(
                reason=ViolationReason.NOT_ALLOWED,
                axis=ViolationAxis.TOOL,
                detail=f"tool not in allowlist: {name}",
            ))
            return False
        if self.processes_used >= self.policy.processes:
            self.violations.append(SandboxViolation(
                reason=ViolationReason.DENY_LIST,
                axis=ViolationAxis.TOOL,
                detail=f"process cap reached ({self.policy.processes}): {name}",
            ))
            return False
        self.processes_used += 1
        return True


class SandboxedRunner:
    """Runs a command under a SandboxPolicy and records violations.

    Usage::

        runner = SandboxedRunner(audit=trail)
        result = runner.run(
            lambda guard: guard.read("/workspace/data.csv"),
            SandboxPolicy(filesystem={"/workspace"}),
        )
        if not result.ok:
            for v in result.violations:
                handle(v)

    The command is a callable receiving the guard; its return value is
    carried in SandboxResult.output. ok is True iff zero violations.
    """

    def __init__(self, audit: AuditTrail | None = None):
        self.audit = audit

    def run(self, cmd, policy: SandboxPolicy) -> SandboxResult:
        guard = SandboxGuard(policy)
        output = cmd(guard)
        self._record_violations(guard.violations)
        return SandboxResult(
            ok=not guard.violations,
            output=output,
            violations=list(guard.violations),
        )

    def _record_violations(self, violations: list[SandboxViolation]) -> None:
        """Write each violation to the audit trail as a typed event."""
        if self.audit is None:
            return
        for v in violations:
            self.audit.log_action(
                identity="sandbox-guard",
                scope=["sandbox"],
                policy_id="sandbox-policy",
                verdict="DENY",
                pre_state_hash="",
                action="SANDBOX_VIOLATION",
                params={
                    "reason": v.reason.value,
                    "axis": v.axis.value,
                    "detail": v.detail,
                },
                mediation="denied",
            )
