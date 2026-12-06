"""Cross-run autonomous check-in with a silent-OK contract.

Distilled from OpenClaw's heartbeat (SA-13): a periodic inspection of system
state that stays SILENT when nothing needs attention. Complements the
run-scoped observer (night sprint) with a standalone, deterministic tick()
that the caller schedules — no internal threads, fully testable.

Checks (each optional, composed from what the caller provides):
- bus_stall:  no bus event newer than max_idle_seconds
- budget:     budget guard reports exhaustion or threshold breach
- signals:    pending (unconfirmed) signal count above max_pending_signals
- failures:   consecutive action failures at/above max_consecutive_failures

The silent-OK contract: HeartbeatResult.report is None when every check
passes; otherwise a human-readable report lists the failing checks.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Protocol

from warden.core.bus import EventBus


class BusLike(Protocol):
    """Minimal bus surface the heartbeat needs (duck-typed)."""

    def events(self, type=None) -> list: ...


class BudgetLike(Protocol):
    """Minimal budget surface the heartbeat needs (duck-typed)."""

    def check(self) -> tuple[bool, str]: ...


@dataclass(frozen=True)
class HeartbeatConfig:
    max_idle_seconds: float = 3600.0
    budget_used_threshold: float = 0.8  # fraction of cap that counts as "tight"
    max_pending_signals: int = 5
    max_consecutive_failures: int = 5


@dataclass(frozen=True)
class HeartbeatResult:
    ok: bool
    checks: dict[str, bool]
    issues: list[str]
    report: str | None = None  # None == silent-OK

    def summary(self) -> str:
        if self.ok:
            return "HEARTBEAT_OK"
        return self.report or "HEARTBEAT issues: " + ", ".join(self.issues)


class Heartbeat:
    """Deterministic periodic check-in over a bus, budget guard and inbox.

    All state sources are injected; nothing is polled from hidden globals.
    `now_fn` is injectable for deterministic tests. `pending_signals_fn` and
    `failure_count_fn` are optional callables so the heartbeat stays decoupled
    from the signal inbox and runner implementations.
    """

    def __init__(
        self,
        bus: BusLike,  # BusLike duck-typed (EventBus satisfies it); tests inject FakeBus
        budget_guard: BudgetLike | None = None,
        config: HeartbeatConfig | None = None,
        now_fn: Callable[[], float] = time.time,
        pending_signals_fn: Callable[[], int] | None = None,
        failure_count_fn: Callable[[], int] | None = None,
    ):
        self.bus = bus
        self.budget_guard = budget_guard
        self.config = config or HeartbeatConfig()
        self.now_fn = now_fn
        self.pending_signals_fn = pending_signals_fn
        self.failure_count_fn = failure_count_fn

    def tick(self) -> HeartbeatResult:
        """Run every configured check; return a silent-OK result or a report."""
        checks: dict[str, bool] = {}
        issues: list[str] = []

        checks["bus_stall"] = self._check_bus_stall()
        if not checks["bus_stall"]:
            issues.append(
                f"bus stalled (no event for >{self.config.max_idle_seconds:.0f}s)"
            )

        budget_ok, budget_reason = self._check_budget()
        checks["budget"] = budget_ok
        if not budget_ok:
            issues.append(f"budget: {budget_reason}")

        if self.pending_signals_fn is not None:
            pending = self.pending_signals_fn()
            checks["signals"] = pending <= self.config.max_pending_signals
            if not checks["signals"]:
                issues.append(
                    f"{pending} pending signals (max {self.config.max_pending_signals})"
                )

        if self.failure_count_fn is not None:
            failures = self.failure_count_fn()
            checks["failures"] = failures < self.config.max_consecutive_failures
            if not checks["failures"]:
                issues.append(
                    f"{failures} consecutive failures "
                    f"(max {self.config.max_consecutive_failures})"
                )

        ok = all(checks.values())
        report = None if ok else self._build_report(checks, issues)
        return HeartbeatResult(ok=ok, checks=checks, issues=issues, report=report)

    def _check_bus_stall(self) -> bool:
        events = self.bus.events()
        if not events:
            return True  # no events yet: a fresh run has nothing to stall on
        last = max(e.timestamp for e in events)
        return (self.now_fn() - last) <= self.config.max_idle_seconds

    def _check_budget(self) -> tuple[bool, str]:
        if self.budget_guard is None:
            return True, "no budget guard attached"
        ok, reason = self.budget_guard.check()
        if not ok:
            return False, reason
        # Threshold check: surface "tight" budgets before hard exhaustion.
        # consumed_usd/max_usd are optional on the guard surface (duck-typed).
        used = getattr(self.budget_guard, "consumed_usd", None)
        cap = getattr(self.budget_guard, "max_usd", None)
        if used is not None and cap and used / cap >= self.config.budget_used_threshold:
            return False, (
                f"{used:.2f}/{cap:.2f} USD used "
                f"(threshold {self.config.budget_used_threshold:.0%})"
            )
        return True, "budget healthy"

    def _build_report(self, checks: dict[str, bool], issues: list[str]) -> str:
        lines = ["HEARTBEAT REPORT"]
        for name, ok in checks.items():
            lines.append(f"  [{'OK' if ok else 'FAIL'}] {name}")
        lines.append("Issues:")
        for issue in issues:
            lines.append(f"  - {issue}")
        return "\n".join(lines)