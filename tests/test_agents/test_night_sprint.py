"""Tests for NightSprint: static fan-out, subprocess timeout, drift observer, report."""

import sys
import tempfile
import time

import pytest

from warden.agents.night_sprint import (
    DriftAlert,
    DriftObserver,
    NightReport,
    NightSprint,
)
from warden.core.bus import EventBus


def _sleep_script(seconds: float, output: str = "done") -> list[str]:
    """Return the command that starts a process sleeping for 'seconds' seconds."""
    return [
        sys.executable,
        "-c",
        f"import time; time.sleep({seconds}); print({output!r})",
    ]


class TestNightReport:
    def test_empty_report(self):
        r = NightReport(
            task_results=[], drift_alerts=[], duration=0.0
        )
        rtext = r.to_text()
        assert isinstance(rtext, str)
        assert "NightSprint" in rtext

    def test_to_text_shows_status(self):
        r = NightReport(
            task_results=[
                {"name": "a", "returncode": 0, "duration": 0.1, "timeout": False},
                {"name": "b", "returncode": 1, "duration": 0.5, "timeout": True},
            ],
            drift_alerts=[],
            duration=1.0,
        )
        rtext = r.to_text()
        assert "a" in rtext
        assert "b" in rtext

    def test_to_text_shows_alerts(self):
        r = NightReport(
            task_results=[],
            drift_alerts=[DriftAlert("loop", "repetitive")],
            duration=0.0,
        )
        rtext = r.to_text()
        assert "loop" in rtext.lower()
        assert "repetitive" in rtext.lower()


class TestDriftObserver:
    def test_no_drift_empty_events(self):
        with tempfile.TemporaryDirectory() as tmp:
            bus = EventBus(run_id="test", path=tmp + "/bus.jsonl")
            obs = DriftObserver(bus=bus, loop_threshold=3, stall_seconds=0.1)
            alerts = obs.poll()
            assert alerts == []

    def test_loop_detected(self):
        """The same (actor, type, payload) repeated loop_threshold times = drift."""
        with tempfile.TemporaryDirectory() as tmp:
            bus = EventBus(run_id="test", path=tmp + "/bus.jsonl")
            # 4 identical events (threshold=3): the loop is detected by the fourth.
            for i in range(4):
                bus.publish(actor="bot", type="tool.run", payload={"cmd": "ls"})
            obs = DriftObserver(bus=bus, loop_threshold=3, stall_seconds=0.1)
            alerts = obs.poll()
            assert any(a.kind == "loop" for a in alerts)

    def test_stall_detected(self):
        """If there are no new events for stall_seconds, a stall is reported."""
        with tempfile.TemporaryDirectory() as tmp:
            bus = EventBus(run_id="test", path=tmp + "/bus.jsonl")
            bus.publish(actor="init", type="run.start", payload={})
            # Wait longer than stall_seconds without new events.
            obs = DriftObserver(bus=bus, loop_threshold=10, stall_seconds=0.05)
            time.sleep(0.1)  # longer than stall_seconds
            alerts = obs.poll()
            assert any(a.kind == "stall" for a in alerts)

    def test_spend_without_progress(self):
        """Spend events without progress events = drift."""
        with tempfile.TemporaryDirectory() as tmp:
            bus = EventBus(run_id="test", path=tmp + "/bus.jsonl")
            # Spending but no progress
            for i in range(5):
                bus.publish(
                    actor="guard",
                    type="budget.record",
                    payload={"cost_usd": float(i), "steps": i},
                )
            obs = DriftObserver(bus=bus, loop_threshold=10, stall_seconds=0.1)
            alerts = obs.poll()
            assert any(a.kind == "spend_without_progress" for a in alerts)

    def test_alert_is_dataclass(self):
        alert = DriftAlert(kind="loop", details="repetitive")
        assert alert.kind == "loop"
        assert alert.details == "repetitive"


class TestNightSprint:
    def test_quick_tasks_complete(self):
        """Short tasks finish with returncode 0."""
        with tempfile.TemporaryDirectory() as tmp:
            bus = EventBus(run_id="test", path=tmp + "/bus.jsonl")
            # Tasks that run sys.exit(0) almost instantly.
            tasks = [
                {"name": "quick-1", "command": [sys.executable, "-c", "exit(0)"]},
                {"name": "quick-2", "command": [sys.executable, "-c", "exit(0)"]},
            ]
            runner = NightSprint(tasks=tasks, bus=bus, timeout=30, poll_interval=0.02)
            report = runner.run()
            assert isinstance(report, NightReport)
            assert len(report.task_results) == 2
            for tr in report.task_results:
                assert tr["returncode"] == 0
                assert tr["timeout"] is False

    def test_timeout_detected(self):
        """A task that sleeps past the timeout yields a result with timeout=True."""
        with tempfile.TemporaryDirectory() as tmp:
            bus = EventBus(run_id="test", path=tmp + "/bus.jsonl")
            tasks = [{"name": "slow", "command": _sleep_script(3.0)}]
            runner = NightSprint(tasks=tasks, bus=bus, timeout=0.2, poll_interval=0.02)
            report = runner.run()
            slow_result = [r for r in report.task_results if r["name"] == "slow"]
            assert len(slow_result) == 1
            assert slow_result[0]["timeout"] is True

    def test_single_task(self):
        """A single task must be reported correctly."""
        with tempfile.TemporaryDirectory() as tmp:
            bus = EventBus(run_id="test", path=tmp + "/bus.jsonl")
            tasks = [{"name": "solo", "command": [sys.executable, "-c", "print('ok')"]}]
            runner = NightSprint(tasks=tasks, bus=bus, timeout=10, poll_interval=0.02)
            report = runner.run()
            assert len(report.task_results) == 1

    def test_empty_tasks(self):
        """No tasks → empty report, duration ~0."""
        with tempfile.TemporaryDirectory() as tmp:
            bus = EventBus(run_id="test", path=tmp + "/bus.jsonl")
            runner = NightSprint(tasks=[], bus=bus, timeout=10, poll_interval=0.02)
            report = runner.run()
            assert len(report.task_results) == 0

    def test_report_is_text(self):
        """NightReport.to_text() returns readable text."""
        with tempfile.TemporaryDirectory() as tmp:
            bus = EventBus(run_id="test", path=tmp + "/bus.jsonl")
            tasks = [{"name": "t1", "command": [sys.executable, "-c", "exit(0)"]}]
            runner = NightSprint(tasks=tasks, bus=bus, timeout=10, poll_interval=0.02)
            report = runner.run()
            text = report.to_text()
            assert isinstance(text, str)
            assert "t1" in text