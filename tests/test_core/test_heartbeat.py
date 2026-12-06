"""Tests for warden.core.heartbeat: silent-OK contract and each check."""
import time

import pytest

from warden.core.bus import EventBus
from warden.core.heartbeat import Heartbeat, HeartbeatConfig, HeartbeatResult


class FakeEvent:
    """Duck-typed bus event carrying only a timestamp."""

    def __init__(self, ts):
        self.timestamp = ts


class FakeBus:
    """Duck-typed bus exposing events() — decouples tests from bus internals."""

    def __init__(self, timestamps):
        self._ts = timestamps

    def events(self, type=None):
        return [FakeEvent(t) for t in self._ts]


class FakeGuard:
    def __init__(self, ok=True, reason="healthy", used=0.0, cap=10.0):
        self._ok, self._reason = ok, reason
        self.consumed_usd, self.max_usd = used, cap

    def check(self):
        return self._ok, self._reason


class TestSilentOK:
    def test_fresh_bus_is_ok(self, tmp_path):
        bus = EventBus(run_id="hb", path=tmp_path / "hb.jsonl")
        hb = Heartbeat(bus, now_fn=lambda: 100.0)
        result = hb.tick()
        assert result.ok
        assert result.report is None  # silent-OK contract
        assert result.summary() == "HEARTBEAT_OK"

    def test_recent_activity_is_ok(self, tmp_path):
        bus = FakeBus([time.time() - 5])
        hb = Heartbeat(bus, now_fn=lambda: time.time())
        result = hb.tick()
        assert result.ok
        assert result.report is None


class TestBusStall:
    def test_stalled_bus_fails(self):
        bus = FakeBus([1000.0])
        hb = Heartbeat(
            bus,
            config=HeartbeatConfig(max_idle_seconds=60.0),
            now_fn=lambda: 10000.0,
        )
        result = hb.tick()
        assert not result.ok
        assert result.checks["bus_stall"] is False
        assert any("stalled" in i for i in result.issues)

    def test_within_idle_window_ok(self):
        bus = FakeBus([1000.0])
        hb = Heartbeat(
            bus,
            config=HeartbeatConfig(max_idle_seconds=600.0),
            now_fn=lambda: 1200.0,  # 200s elapsed < 600s
        )
        assert hb.tick().ok


class TestBudget:
    def test_no_guard_is_ok(self):
        bus = FakeBus([time.time()])
        hb = Heartbeat(bus, now_fn=lambda: time.time())
        result = hb.tick()
        assert result.checks["budget"] is True

    def test_hard_exhaustion_fails(self):
        bus = FakeBus([time.time()])
        guard = FakeGuard(ok=False, reason="cap reached")
        hb = Heartbeat(bus, budget_guard=guard, now_fn=lambda: time.time())
        result = hb.tick()
        assert not result.checks["budget"]
        assert any("cap reached" in i for i in result.issues)

    def test_threshold_breach_fails_before_hard_cap(self):
        bus = FakeBus([time.time()])
        guard = FakeGuard(ok=True, used=9.0, cap=10.0)  # 90% >= 80% threshold
        hb = Heartbeat(bus, budget_guard=guard, now_fn=lambda: time.time())
        result = hb.tick()
        assert not result.checks["budget"]
        assert any("threshold" in i for i in result.issues)

    def test_healthy_budget_ok(self):
        bus = FakeBus([time.time()])
        guard = FakeGuard(ok=True, used=1.0, cap=10.0)  # 10% < 80%
        hb = Heartbeat(bus, budget_guard=guard, now_fn=lambda: time.time())
        assert hb.tick().checks["budget"] is True


class TestSignalsAndFailures:
    def test_pending_signals_above_max_fails(self):
        bus = FakeBus([time.time()])
        hb = Heartbeat(
            bus,
            config=HeartbeatConfig(max_pending_signals=5),
            now_fn=lambda: time.time(),
            pending_signals_fn=lambda: 10,
        )
        result = hb.tick()
        assert not result.checks["signals"]
        assert any("pending signals" in i for i in result.issues)

    def test_consecutive_failures_at_max_fails(self):
        bus = FakeBus([time.time()])
        hb = Heartbeat(
            bus,
            config=HeartbeatConfig(max_consecutive_failures=5),
            now_fn=lambda: time.time(),
            failure_count_fn=lambda: 5,  # 5 >= 5 -> fail
        )
        result = hb.tick()
        assert not result.checks["failures"]
        assert any("consecutive failures" in i for i in result.issues)

    def test_failures_below_max_ok(self):
        bus = FakeBus([time.time()])
        hb = Heartbeat(
            bus,
            config=HeartbeatConfig(max_consecutive_failures=5),
            now_fn=lambda: time.time(),
            failure_count_fn=lambda: 2,
        )
        assert hb.tick().checks["failures"] is True


class TestReport:
    def test_report_lists_all_issues(self):
        bus = FakeBus([1000.0])
        guard = FakeGuard(ok=False, reason="spent")
        hb = Heartbeat(
            bus,
            budget_guard=guard,
            config=HeartbeatConfig(max_idle_seconds=1.0),
            now_fn=lambda: 9999.0,
            pending_signals_fn=lambda: 99,
            failure_count_fn=lambda: 99,
        )
        result = hb.tick()
        assert not result.ok
        assert result.report is not None
        assert "HEARTBEAT REPORT" in result.report
        assert "[FAIL] bus_stall" in result.report
        assert "[FAIL] budget" in result.report
        assert "[FAIL] signals" in result.report
        assert "[FAIL] failures" in result.report
        assert result.summary() == result.report

    def test_ok_result_has_no_report(self):
        bus = FakeBus([time.time()])
        hb = Heartbeat(bus, now_fn=lambda: time.time())
        result = hb.tick()
        assert result.ok
        assert result.report is None