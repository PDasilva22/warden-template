"""Tests for the run reporter: cost, steps, event mix, governance overhead."""

import pytest

from warden.core.bus import EventBus
from warden.governance.budget import BudgetGuard, PriceBook
from warden.observability.reporter import RunReporter
from warden.observability.tracer import Tracer


@pytest.fixture
def bus(tmp_path):
    return EventBus(run_id="run-rep", path=tmp_path / "bus.jsonl")


@pytest.fixture
def tracer(tmp_path):
    return Tracer(run_id="run-rep", path=tmp_path / "traces.jsonl")


@pytest.fixture
def guard():
    return BudgetGuard(max_usd=10.0, max_steps=100)


def populate(bus, guard, tracer):
    """Simulate a small governed run: policy checks, gates, approvals."""
    pb = PriceBook(prices={"m": {"input": 1.0, "output": 1.0}})
    guard.record_usage("m", input_tokens=500_000, output_tokens=500_000,
                       price_book=pb)
    bus.publish("agent", "step.start", {"step": 1})
    bus.publish("policy-engine", "policy.decision",
                {"action": "read_file", "decision": "ALLOW", "rule": "reads"})
    bus.publish("policy-engine", "policy.decision",
                {"action": "deploy", "decision": "REQUIRE_APPROVAL",
                 "rule": "prod", "approvers": ["alice"]})
    bus.publish("hitl-router", "hitl.requested",
                {"token_id": "t1", "approvers": ["alice"]})
    bus.publish("hitl-router", "hitl.approved", {"token_id": "t1"})
    bus.publish("gates", "gate.evaluated", {"passed": True, "g1": 0.97})
    bus.publish("agent", "step.end", {"step": 1})
    with tracer.span("root.step", step=1):
        with tracer.span("llm.call"):
            pass


class TestRunReporter:
    def test_report_contains_cost_from_guard(self, bus, guard, tracer):
        populate(bus, guard, tracer)
        report = RunReporter(bus, tracer).summarize(guard=guard)
        assert report["cost"]["consumed_usd"] == pytest.approx(1.0)
        assert report["cost"]["max_usd"] == 10.0

    def test_report_counts_steps(self, bus, guard, tracer):
        populate(bus, guard, tracer)
        report = RunReporter(bus, tracer).summarize(guard=guard)
        assert report["steps"]["consumed"] == guard.consumed_steps
        assert report["steps"]["max"] == guard.max_steps

    def test_report_events_by_type(self, bus, guard, tracer):
        populate(bus, guard, tracer)
        report = RunReporter(bus, tracer).summarize(guard=guard)
        assert report["events"]["total"] == len(bus.events())
        assert report["events"]["by_type"]["policy.decision"] == 2
        assert report["events"]["by_type"]["step.start"] == 1

    def test_governance_overhead_counters(self, bus, guard, tracer):
        populate(bus, guard, tracer)
        report = RunReporter(bus, tracer).summarize(guard=guard)
        gov = report["governance"]
        assert gov["policy_checks"] == 2
        assert gov["gate_evaluations"] == 1
        assert gov["approvals_requested"] == 1
        assert gov["approvals_granted"] == 1

    def test_gated_actions_percentage(self, bus, guard, tracer):
        populate(bus, guard, tracer)
        report = RunReporter(bus, tracer).summarize(guard=guard)
        # 2 decisiones de política, 1 gated (REQUIRE_APPROVAL) -> 50%
        assert report["governance"]["gated_percentage"] == pytest.approx(50.0)

    def test_gated_percentage_without_decisions(self, bus, guard, tracer):
        bus.publish("agent", "step.start", {})
        report = RunReporter(bus, tracer).summarize(guard=guard)
        assert report["governance"]["gated_percentage"] == 0.0

    def test_span_metrics_from_tracer(self, bus, guard, tracer):
        populate(bus, guard, tracer)
        report = RunReporter(bus, tracer).summarize(guard=guard)
        assert report["tracing"]["spans"] == 2
        assert report["tracing"]["root_spans"] == 1

    def test_report_without_guard_omits_cost(self, bus, guard, tracer):
        populate(bus, guard, tracer)
        report = RunReporter(bus, tracer).summarize()
        assert report["cost"] is None

    def test_report_is_json_serializable(self, bus, guard, tracer):
        import json
        populate(bus, guard, tracer)
        report = RunReporter(bus, tracer).summarize(guard=guard)
        text = json.dumps(report, sort_keys=True)
        assert "governance" in text

    def test_report_can_be_published_to_bus(self, bus, guard, tracer):
        populate(bus, guard, tracer)
        reporter = RunReporter(bus, tracer)
        reporter.publish_report(guard=guard)
        summaries = bus.events("run.summary")
        assert len(summaries) == 1
        assert summaries[0].payload["events"]["total"] >= 7
        assert bus.verify_chain()

    def test_empty_run_report(self, bus, guard, tracer):
        report = RunReporter(bus, tracer).summarize(guard=guard)
        assert report["events"]["total"] == 0
        assert report["governance"]["policy_checks"] == 0
        assert report["governance"]["gated_percentage"] == 0.0


def test_approval_latency_with_the_shipped_router(tmp_path):
    """HitlRouter events carry the timestamps the latency metric needs."""
    from warden.governance.hitl import ActionRequest, HitlRouter

    bus = EventBus(run_id="r", path=tmp_path / "bus.jsonl")
    router = HitlRouter(bus=bus)
    token = router.request_approval(ActionRequest("deploy", "deploy", "prod"), ["alice"])
    router.approve(token.token_id, "alice")

    latency = RunReporter(bus).summarize()["governance"]["approval_latency_seconds"]
    assert latency is not None and latency >= 0
