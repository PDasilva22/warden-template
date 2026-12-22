"""NightSprint: fan-out of overnight tasks with a drift observer.

Launches a static set of tasks in parallel (stdlib subprocess), watches
the timeout of each one, and a parallel observer consumes the event bus
looking for drift: loops (excessive repetition), spending without
progress, and stalls (silence). When it finishes, it produces a readable
plain-text report (NightReport).

Everything here uses only the stdlib: subprocess, threading, time, etc.
"""

from __future__ import annotations

import subprocess
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from warden.core.bus import EventBus


@dataclass
class DriftAlert:
    """A drift alert raised by the observer."""

    kind: str  # "loop" | "stall" | "spend_without_progress"
    details: str


@dataclass
class NightReport:
    """Final NightSprint report, in readable plain text."""

    task_results: list[dict[str, Any]] = field(default_factory=list)
    drift_alerts: list[DriftAlert] = field(default_factory=list)
    duration: float = 0.0

    def to_text(self) -> str:
        """Render a readable plain-text report.

        Format:
            NightSprint report
            ──────────────────
            Duration: Ns

            Tasks:
              [task-name] exit=0  duration=0.0s  timeout=no
              [task-name] exit=1  duration=0.5s  timeout=yes

            Drift alerts:
              loop: repetitive
              stall: silent
            (none)
        """
        lines: list[str] = [
            "NightSprint report",
            "=" * 20,
            f"Duration: {self.duration:.2f}s",
            "",
            "Tasks:",
        ]
        for tr in self.task_results:
            name = tr["name"]
            rc = tr["returncode"]
            dur = tr["duration"]
            timeout = tr["timeout"]
            lines.append(
                f"  [{name}] exit={rc}  duration={dur:.2f}s  timeout={'yes' if timeout else 'no'}"
            )
        lines.append("")
        if self.drift_alerts:
            lines.append("Drift alerts:")
            for alert in self.drift_alerts:
                lines.append(f"  {alert.kind}: {alert.details}")
        else:
            lines.append("Drift alerts: (none)")
        return "\n".join(lines)


class DriftObserver:
    """Drift observer: consumes bus events and detects anomalies.

    Detections:
      - loop: the same (actor, type, payload) repeats >= loop_threshold times.
      - stall: no new events for >= stall_seconds (and there were earlier events).
      - spend_without_progress: many spend events with no progress events.
    """

    PROGRESS_TYPES = frozenset(
        {"task.complete", "step.done", "progress", "task.progress", "sprint.complete"}
    )
    BUDGET_TYPES = frozenset({"budget.record", "cost.record", "spend"})

    def __init__(
        self,
        bus: EventBus | None,
        loop_threshold: int = 3,
        stall_seconds: float = 0.5,
    ) -> None:
        self.bus = bus
        self.loop_threshold = loop_threshold
        self.stall_seconds = stall_seconds
        self._last_seen_seq: int = 0

    def poll(self) -> list[DriftAlert]:
        """Read new events from the bus and detect drift."""
        alerts: list[DriftAlert] = []
        if self.bus is None:
            return alerts

        events = self.bus.events()
        if not events:
            return alerts

        new_events = events[self._last_seen_seq :]
        self._last_seen_seq = len(events)
        if not new_events:
            return alerts

        # Loop: the same (actor, type, payload) repeated >= loop_threshold times.
        triple_counter: Counter[tuple[str, str, str]] = Counter()
        for ev in new_events:
            triple_counter[(ev.actor, ev.type, str(ev.payload))] += 1
        for (actor, etype, _canonical), count in triple_counter.items():
            if count >= self.loop_threshold:
                alerts.append(
                    DriftAlert(
                        kind="loop",
                        details=(
                            f"Excessive repetition: actor={actor}, type={etype} "
                            f"({count}x in window)"
                        ),
                    )
                )

        # Stall: the last event is older than stall_seconds.
        latest_ts = events[-1].timestamp
        idle = time.time() - latest_ts
        if idle > self.stall_seconds:
            alerts.append(
                DriftAlert(
                    kind="stall",
                    details=(
                        f"No new events for {idle:.1f}s "
                        f"(threshold {self.stall_seconds:.1f}s)"
                    ),
                )
            )

        # Spend without progress: spending recorded with no progress event.
        budget_events = [e for e in new_events if e.type in self.BUDGET_TYPES]
        progress_events = [e for e in new_events if e.type in self.PROGRESS_TYPES]
        if len(budget_events) >= 3 and not progress_events:
            alerts.append(
                DriftAlert(
                    kind="spend_without_progress",
                    details=(
                        f"{len(budget_events)} spend events "
                        "without progress events"
                    ),
                )
            )

        return alerts


class NightSprint:
    """Launches tasks in a static fan-out and watches them with a drift observer.

    All subprocesses run in parallel; each one has a timeout.
    The observer consumes the event bus in parallel, looking for drift.
    When it finishes, it returns a readable NightReport.
    """

    def __init__(
        self,
        tasks: list[dict[str, Any]],
        bus: EventBus | None = None,
        timeout: float = 30.0,
        poll_interval: float = 0.05,
        observer_interval: float = 0.05,
    ) -> None:
        self.tasks = tasks
        self.bus = bus
        self.timeout = timeout
        self.poll_interval = poll_interval
        self.observer_interval = observer_interval
        self._drift_alerts: list[DriftAlert] = []
        self._observer_thread: threading.Thread | None = None
        self._observer_done = threading.Event()
        self._alerts_lock = threading.Lock()

    def _observer_loop(self) -> None:
        """Thread loop that consumes the bus and detects drift."""
        observer = DriftObserver(self.bus)
        while not self._observer_done.is_set():
            alerts = observer.poll()
            if alerts:
                with self._alerts_lock:
                    self._drift_alerts.extend(alerts)
            self._observer_done.wait(self.observer_interval)

    def run(self) -> NightReport:
        """Run every task and return the final report.

        Returns:
            NightReport with task results, drift alerts and duration.
        """
        t0 = time.monotonic()
        self._observer_done.clear()
        self._drift_alerts = []

        # Start the observer
        self._observer_thread = threading.Thread(
            target=self._observer_loop, daemon=True
        )
        self._observer_thread.start()

        # Publish sprint.start
        if self.bus is not None:
            self.bus.publish(
                actor="sprint",
                type="sprint.start",
                payload={"n_tasks": len(self.tasks), "timeout": self.timeout},
            )

        # Fan-out: start every subprocess in parallel
        deadline = t0 + self.timeout
        procs: dict[str, subprocess.Popen] = {}
        task_states: dict[str, dict[str, Any]] = {}

        for task in self.tasks:
            name = task["name"]
            cmd = task["command"]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            procs[name] = proc
            task_states[name] = {"returncode": None, "timeout": False, "duration": 0.0}

        # Wait loop: poll until all done or timeout
        try:
            for name, proc in procs.items():
                elapsed = time.monotonic() - t0
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    # Timeout expired
                    proc.kill()
                    proc.wait()
                    task_states[name] = {
                        "name": name,
                        "returncode": proc.returncode,
                        "timeout": True,
                        "duration": self.timeout,
                    }
                    if self.bus is not None:
                        self.bus.publish(
                            actor="sprint",
                            type="task.timeout",
                            payload={"task": name, "timeout": self.timeout},
                        )
                    continue

                try:
                    out, err = proc.communicate(timeout=remaining)
                    duration = time.monotonic() - t0
                    task_states[name] = {
                        "name": name,
                        "returncode": proc.returncode,
                        "timeout": False,
                        "duration": duration,
                    }
                    if self.bus is not None:
                        self.bus.publish(
                            actor="sprint",
                            type="task.complete",
                            payload={
                                "task": name,
                                "exit_code": proc.returncode,
                                "duration": duration,
                            },
                        )
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    task_states[name] = {
                        "name": name,
                        "returncode": proc.returncode,
                        "timeout": True,
                        "duration": self.timeout,
                    }
                    if self.bus is not None:
                        self.bus.publish(
                            actor="sprint",
                            type="task.timeout",
                            payload={"task": name, "timeout": self.timeout},
                        )
        except KeyboardInterrupt:
            pass  # Let cleanup proceed

        # Stop the observer and collect its alerts
        self._observer_done.set()
        if self._observer_thread:
            self._observer_thread.join(timeout=1.0)
        # One last observer poll to catch post-sprint drift
        if self.bus is not None:
            observer_final = DriftObserver(self.bus)
            self._drift_alerts.extend(observer_final.poll())

        duration = time.monotonic() - t0

        if self.bus is not None:
            self.bus.publish(
                actor="sprint",
                type="sprint.complete",
                payload={"duration": duration, "alerts": len(self._drift_alerts)},
            )

        return NightReport(
            task_results=list(task_states.values()),
            drift_alerts=list(self._drift_alerts),
            duration=duration,
        )