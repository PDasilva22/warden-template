"""Run reporter: the cost of governing, measured honestly.

A governance harness that cannot say what governance COSTS is asking to
be switched off. The reporter aggregates the run's event bus, tracer and
budget guard into one summary that answers:

- What did the run spend?            (cost from the BudgetGuard)
- How far did it get?                (steps consumed / max)
- What happened?                     (events by type)
- What did governance cost?          (policy checks, gate evaluations,
                                      approvals requested/granted — the
                                      overhead of governing itself)
- How much was gated?                (% of policy decisions that were
                                      not plain ALLOW, and approval
                                      latency when approvals happened)

The report is a pure projection: it reads the bus and the tracer, mutates
nothing, and can itself be published back to the bus as a `run.summary`
event — the summary becomes part of the tamper-evident trail.

Pure stdlib.
"""

from __future__ import annotations

from collections import Counter

from warden.core.bus import EventBus
from warden.governance.budget import BudgetGuard
from warden.observability.tracer import Tracer

# Governance event types this reporter knows how to count. Extending the
# harness means extending this table — the overhead accounting is
# explicit, not magic.
_POLICY_DECISION = "policy.decision"
_GATE_EVALUATED = "gate.evaluated"
_HITL_REQUESTED = "hitl.requested"
_HITL_APPROVED = "hitl.approved"
_HITL_REJECTED = "hitl.rejected"

# Policy decisions that consume human attention (i.e. are "gated").
_GATED_DECISIONS = {"REQUIRE_APPROVAL", "DENY"}


class RunReporter:
    """Summarizes one governed run from bus + tracer + budget guard.

    Usage::

        reporter = RunReporter(bus, tracer)
        report = reporter.summarize(guard=guard)
        reporter.publish_report(guard=guard)  # summary joins the trail
    """

    def __init__(self, bus: EventBus, tracer: Tracer | None = None):
        self.bus = bus
        self.tracer = tracer

    def summarize(self, guard: BudgetGuard | None = None) -> dict:
        """Build the run summary dict. Pure read; no side effects."""
        events = self.bus.events()
        by_type = Counter(e.type for e in events)

        # -- governance overhead counters ---------------------------------
        policy_checks = by_type[_POLICY_DECISION]
        gate_evaluations = by_type[_GATE_EVALUATED]
        approvals_requested = by_type[_HITL_REQUESTED]
        approvals_granted = by_type[_HITL_APPROVED]
        approvals_rejected = by_type[_HITL_REJECTED]

        # -- gated percentage ----------------------------------------------
        gated = sum(
            1 for e in events
            if e.type == _POLICY_DECISION
            and e.payload.get("decision") in _GATED_DECISIONS
        )
        gated_percentage = (gated / policy_checks * 100.0) if policy_checks else 0.0

        # -- approval latency (when timestamps exist in payloads) -----------
        approval_latency = self._approval_latency(events)

        # -- tracing ---------------------------------------------------------
        tracing: dict = {"spans": 0, "root_spans": 0}
        if self.tracer is not None:
            tracing = {
                "spans": len(self.tracer.spans()),
                "root_spans": len(self.tracer.spans(root_only=True)),
            }

        return {
            "run_id": self.bus.run_id,
            "cost": guard.summary() if guard is not None else None,
            "steps": {
                "consumed": guard.consumed_steps if guard else 0,
                "max": guard.max_steps if guard else 0,
            },
            "events": {
                "total": len(events),
                "by_type": dict(sorted(by_type.items())),
            },
            "governance": {
                "policy_checks": policy_checks,
                "gate_evaluations": gate_evaluations,
                "approvals_requested": approvals_requested,
                "approvals_granted": approvals_granted,
                "approvals_rejected": approvals_rejected,
                "gated_actions": gated,
                "gated_percentage": round(gated_percentage, 2),
                "approval_latency_seconds": approval_latency,
            },
            "tracing": tracing,
        }

    def _approval_latency(self, events: list) -> float | None:
        """Mean seconds between approval request and resolution.

        Latency is computed from timestamps carried in the payloads
        (`requested_at` / `resolved_at`) when present; without them the
        metric is reported as None rather than guessed.
        """
        requested = {
            e.payload.get("token_id"): e.payload.get("requested_at")
            for e in events if e.type == _HITL_REQUESTED
        }
        latencies = []
        for e in events:
            if e.type in (_HITL_APPROVED, _HITL_REJECTED):
                token_id = e.payload.get("token_id")
                resolved_at = e.payload.get("resolved_at")
                req_at = requested.get(token_id)
                if req_at is not None and resolved_at is not None:
                    latencies.append(resolved_at - req_at)
        if not latencies:
            return None
        return round(sum(latencies) / len(latencies), 3)

    def publish_report(self, guard: BudgetGuard | None = None) -> dict:
        """Summarize AND publish the summary to the bus as `run.summary`.

        The report becomes part of the hash-chained trail: a run whose
        summary was tampered with fails chain verification.
        """
        report = self.summarize(guard=guard)
        self.bus.publish(actor="run-reporter", type="run.summary", payload=report)
        return report
