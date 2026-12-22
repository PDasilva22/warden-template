"""GovernedRunner: the heart of the harness — every action goes through four gates.

Distilled idea (not copied): an agent runner without governance is a loop
with permissions. Here every agent action goes through these gates, in this
order and fail-closed:

1. POLICY    — PolicyEngine.evaluate decides ALLOW / DENY / REQUIRE_APPROVAL.
   DENY and REQUIRE_APPROVAL stop BEFORE executing (nothing ever runs "just
   in case"): the decision is recorded and the exception propagates.
2. BUDGET    — BudgetGuard.check_or_raise at the edge of the loop. An
   exceeded cap stops the run; there is no "continue with debt".
3. CONTRACT  — allows_effect / allows_tool are fail-closed: whatever is not
   listed is forbidden. The contract budget is checked on top of the global
   budget (double ledger: the run's and the committed one).
4. EXECUTION — the agent executes; the result is published on the bus.

A stuck detector also prevents the "charitable" infinite loop: a streak of N
consecutive failures (default 5) or a failure ratio >= 0.8 in a sliding
window of 20 actions stops the run with StuckRunError.

Propagation design: governed stops (PolicyDeniedAction, BudgetExceeded,
ContractDeniedError, StuckRunError) are NEVER swallowed — they are published
on the bus and propagate to the caller. RunResult only describes the success
path (or the explicit stop with stop_on_error=True).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Protocol

from warden.core.bus import EventBus
from warden.core.contracts import Contract, ContractError, ContractState
from warden.core.policy import Action, PolicyEngine
from warden.governance.audit import AuditTrail
from warden.governance.budget import BudgetExceeded, BudgetGuard


# ---------------------------------------------------------------------------
# Runner exceptions (all of them propagate; none is swallowed)
# ---------------------------------------------------------------------------

class RunError(Exception):
    """Base class for the runner's governed stops."""


class PolicyDeniedAction(RunError):
    """The policy denied the action (DENY, or REQUIRE_APPROVAL without approval)."""

    def __init__(self, tool: str, rule_name: str, decision: str):
        self.tool = tool
        self.rule_name = rule_name
        self.decision = decision
        super().__init__(
            f"Policy denied action '{tool}' (rule={rule_name}, decision={decision})"
        )


class ContractDeniedError(RunError):
    """The contract does not allow the action's effect or tool."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


class StuckRunError(RunError):
    """The run is stuck: failure streak or high ratio in the window."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(f"Stuck run: {reason}")


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

@dataclass
class AgentAction:
    """An action the agent intends to take, before it is governed.

    `tool` is the tool name; `effect` the class of effect
    (read/write/delete/network...) that the contract allows or forbids;
    `estimated_cost_usd` the expected cost the runner records when the
    action succeeds.
    """

    tool: str
    effect: str
    params: dict = field(default_factory=dict)
    estimated_cost_usd: float = 0.0


@dataclass
class RunResult:
    """Result of a completed governed run.

    `steps_used` and `cost_usd` are deltas of the run's ledger (what THIS run
    consumed), not absolute totals: that makes the runner reusable over a
    shared BudgetGuard.
    """

    success: bool
    output: Any = None
    steps_used: int = 0
    cost_usd: float = 0.0
    error: str | None = None


class Agent(Protocol):
    """Minimal contract of a governed agent.

    `step` returns the next action (or None to end the loop); `execute`
    actually performs it. The runner NEVER executes without passing the four
    gates: the agent expresses intentions, the harness governs them.
    """

    agent_id: str

    def step(self, context: dict) -> AgentAction | None:
        ...

    def execute(self, action: AgentAction, context: dict) -> Any:
        ...


class StuckDetector:
    """Detects stuck runs with two independent rules.

    1. Streaks: N consecutive failures (default 5). A success resets it.
    2. Sliding window: >= `failure_ratio` failures (default 0.8) in the last
       `window` actions (default 20), only once the window is full — so a
       bad start does not trigger it too early.

    Either one triggers StuckRunError in the runner.
    """

    def __init__(
        self,
        max_consecutive: int = 5,
        window: int = 20,
        failure_ratio: float = 0.8,
    ):
        if max_consecutive < 1:
            raise ValueError("max_consecutive must be >= 1")
        if window < 1:
            raise ValueError("window must be >= 1")
        if not 0 < failure_ratio <= 1:
            raise ValueError("failure_ratio must be in (0, 1]")
        self.max_consecutive = max_consecutive
        self.window = window
        self.failure_ratio = failure_ratio
        self._outcomes: deque[bool] = deque(maxlen=window)
        self._consecutive = 0

    def record(self, success: bool) -> None:
        self._outcomes.append(success)
        if success:
            self._consecutive = 0
        else:
            self._consecutive += 1

    @property
    def triggered(self) -> bool:
        if self._consecutive >= self.max_consecutive:
            return True
        if len(self._outcomes) >= self.window:
            failures = sum(1 for ok in self._outcomes if not ok)
            if failures / len(self._outcomes) >= self.failure_ratio:
                return True
        return False

    @property
    def reason(self) -> str:
        if self._consecutive >= self.max_consecutive:
            return f"{self._consecutive} consecutive action failures"
        failures = sum(1 for ok in self._outcomes if not ok)
        return (
            f"failure ratio {failures}/{len(self._outcomes)} "
            f">= {self.failure_ratio} in last {self.window} actions"
        )

    def reset(self) -> None:
        self._outcomes.clear()
        self._consecutive = 0


# ---------------------------------------------------------------------------
# The runner
# ---------------------------------------------------------------------------

class GovernedRunner:
    """Runs an agent under contract: policy + budget + bus + audit.

    Usage::

        runner = GovernedRunner(policy, budget, bus)
        result = runner.run(agent, contract, context={"topic": "x"})

    Stuck parameters (design defaults): `max_consecutive_failures=5`,
    `failure_window=20`, `failure_ratio=0.8`. With `stop_on_error=True`, an
    execution failure returns RunResult(success=False) instead of letting
    the agent retry; governed stops always propagate.
    """

    def __init__(
        self,
        policy: PolicyEngine,
        budget: BudgetGuard,
        bus: EventBus,
        audit: AuditTrail | None = None,
        *,
        stop_on_error: bool = False,
        max_consecutive_failures: int = 5,
        failure_window: int = 20,
        failure_ratio: float = 0.8,
    ):
        self.policy = policy
        self.budget = budget
        self.bus = bus
        self.audit = audit
        self.stop_on_error = stop_on_error
        self._max_consecutive = max_consecutive_failures
        self._window = failure_window
        self._ratio = failure_ratio

    # -- public API -------------------------------------------------------

    def run(self, agent: Agent, contract: Contract, context: dict | None = None) -> RunResult:
        """Run the governed loop until the agent has no more actions.

        Fail-closed at every boundary: a contract that is not ACTIVE, a
        policy DENY, an exceeded budget or a stuck run propagate their
        exception after leaving a trace on the bus (and in the audit trail
        if one is attached).
        """
        context = dict(context or {})
        if contract.state is not ContractState.ACTIVE:
            raise ContractError(
                f"Contract must be ACTIVE to run (state={contract.state.value})"
            )

        start_usd = self.budget.consumed_usd
        start_steps = self.budget.consumed_steps
        detector = StuckDetector(self._max_consecutive, self._window, self._ratio)

        self.bus.publish(actor="runner", type="run.init", payload={
            "agent_id": self._agent_id(agent),
            "contract_fingerprint": contract.fingerprint,
            "purpose": contract.purpose,
        })

        last_output: Any = None
        index = 0
        while True:
            action = agent.step(context)
            if action is None:
                break
            outcome = self._gate_and_execute(agent, action, contract, context, index, detector)
            if isinstance(outcome, _Stopped):
                return RunResult(
                    success=False,
                    output=None,
                    steps_used=self.budget.consumed_steps - start_steps,
                    cost_usd=self.budget.consumed_usd - start_usd,
                    error=outcome.error,
                )
            if not isinstance(outcome, _Continue):
                last_output = outcome
            index += 1

        # Final fail-closed check: the last cost may have exceeded a cap, and
        # the contract's committed budget counts as much as the global one.
        self._final_budget_check(contract)

        steps_used = self.budget.consumed_steps - start_steps
        cost_usd = self.budget.consumed_usd - start_usd
        self.bus.publish(actor="runner", type="run.completed", payload={
            "success": True,
            "steps_used": steps_used,
            "cost_usd": cost_usd,
        })
        return RunResult(
            success=True,
            output=last_output,
            steps_used=steps_used,
            cost_usd=cost_usd,
            error=None,
        )

    # -- per-action gates ----------------------------------------------------

    def _gate_and_execute(
        self,
        agent: Agent,
        action: AgentAction,
        contract: Contract,
        context: dict,
        index: int,
        detector: StuckDetector,
    ) -> Any:
        """Apply the four gates and execute. Raises (never swallows) the stops."""
        gate_ctx = {
            **context,
            "action": action.tool,
            "tool": action.tool,
            "effect": action.effect,
            "params": action.params,
        }

        # -- gate 1: policy ----------------------------------------------
        decision = self.policy.evaluate(action.tool, gate_ctx)
        if decision.action is Action.DENY:
            self._fail_event(agent, action, index, "policy_denied", rule=decision.rule_name)
            self._audit(agent, action, decision.rule_name, "DENY", "denied")
            raise PolicyDeniedAction(action.tool, decision.rule_name, "DENY")
        if decision.action is Action.REQUIRE_APPROVAL:
            # Fail-closed: without an explicit approval, the action does not pass.
            self._fail_event(agent, action, index, "approval_required", rule=decision.rule_name)
            self._audit(agent, action, decision.rule_name, "REQUIRE_APPROVAL", "denied")
            raise PolicyDeniedAction(action.tool, decision.rule_name, "REQUIRE_APPROVAL")

        # -- gate 2: run budget --------------------------------------------
        try:
            self.budget.check_or_raise()
        except BudgetExceeded as exc:
            self._fail_event(agent, action, index, "budget_exceeded", error=exc.reason)
            self.bus.publish(actor="runner", type="run.budget_exceeded", payload={
                "reason": exc.reason,
            })
            raise

        # -- the contract's committed budget (second ledger) ----------------
        if not contract.check_budget(self.budget.consumed_usd, self.budget.consumed_steps):
            reason = (
                f"contract budget exceeded: {self.budget.consumed_usd:.4f}/"
                f"{contract.budget_usd:.4f} usd, "
                f"{self.budget.consumed_steps}/{contract.budget_steps} steps"
            )
            self._fail_event(agent, action, index, "contract_budget_exceeded", error=reason)
            self.bus.publish(actor="runner", type="run.budget_exceeded", payload={"reason": reason})
            raise BudgetExceeded(reason, self.budget.consumed_usd, contract.budget_usd)

        # -- gate 3: fail-closed contract (effect and tool) -----------------
        if not contract.allows_effect(action.effect):
            self._fail_event(agent, action, index, "effect_denied")
            self._audit(agent, action, decision.rule_name, "DENY", "denied")
            raise ContractDeniedError(f"Effect '{action.effect}' not allowed by contract")
        if not contract.allows_tool(action.tool):
            self._fail_event(agent, action, index, "tool_denied")
            self._audit(agent, action, decision.rule_name, "DENY", "denied")
            raise ContractDeniedError(f"Tool '{action.tool}' not listed in contract")

        # -- gate 4: governed execution -------------------------------------
        self._audit(agent, action, decision.rule_name, decision.action.value, "auto")
        self.bus.publish(actor=self._agent_id(agent), type="action.started", payload={
            "index": index,
            "tool": action.tool,
            "effect": action.effect,
            "params": action.params,
        })
        try:
            output = agent.execute(action, context)
        except Exception as exc:
            self._fail_event(agent, action, index, "execution_error", error=str(exc))
            # Failures consume compute too: they are recorded as a step.
            self.budget.record_step()
            detector.record(False)
            if self.stop_on_error:
                return _Stopped(str(exc))
            if detector.triggered:
                self.bus.publish(actor="runner", type="run.stuck", payload={
                    "reason": detector.reason,
                })
                raise StuckRunError(detector.reason)
            return _Continue()

        # Success: record cost and step, then check the cap again.
        self.budget.record_step()
        self.budget.consumed_usd += action.estimated_cost_usd
        detector.record(True)
        self.bus.publish(actor=self._agent_id(agent), type="action.completed", payload={
            "index": index,
            "tool": action.tool,
            "effect": action.effect,
        })
        try:
            self.budget.check_or_raise()
        except BudgetExceeded as exc:
            self.bus.publish(actor="runner", type="run.budget_exceeded", payload={
                "reason": exc.reason,
            })
            raise
        return output

    # -- helpers -------------------------------------------------------------

    def _final_budget_check(self, contract: Contract) -> None:
        try:
            self.budget.check_or_raise()
        except BudgetExceeded as exc:
            self.bus.publish(actor="runner", type="run.budget_exceeded", payload={
                "reason": exc.reason,
            })
            raise
        if not contract.check_budget(self.budget.consumed_usd, self.budget.consumed_steps):
            reason = (
                f"contract budget exceeded at end of run: {self.budget.consumed_usd:.4f}/"
                f"{contract.budget_usd:.4f} usd, "
                f"{self.budget.consumed_steps}/{contract.budget_steps} steps"
            )
            self.bus.publish(actor="runner", type="run.budget_exceeded", payload={"reason": reason})
            raise BudgetExceeded(reason, self.budget.consumed_usd, contract.budget_usd)

    def _fail_event(
        self,
        agent: Agent,
        action: AgentAction,
        index: int,
        reason: str,
        error: str | None = None,
        rule: str | None = None,
    ) -> None:
        payload: dict = {
            "index": index,
            "tool": action.tool,
            "effect": action.effect,
            "reason": reason,
        }
        if error is not None:
            payload["error"] = error
        if rule is not None:
            payload["rule"] = rule
        self.bus.publish(actor=self._agent_id(agent), type="action.failed", payload=payload)

    def _audit(
        self,
        agent: Agent,
        action: AgentAction,
        policy_id: str,
        verdict: str,
        mediation: str,
    ) -> None:
        """Record the action's minimal MAEB bundle (if an audit trail is attached)."""
        if self.audit is None:
            return
        self.audit.log_action(
            identity=self._agent_id(agent),
            scope=[action.effect],
            policy_id=policy_id,
            verdict=verdict,
            pre_state_hash=self.bus.last_hash,
            action=action.tool,
            params=dict(action.params),
            mediation=mediation,
        )

    @staticmethod
    def _agent_id(agent: Agent) -> str:
        return getattr(agent, "agent_id", "agent")


class _Stopped:
    """Internal signal: stop_on_error stopped the run; carries the error."""

    def __init__(self, error: str):
        self.error = error


class _Continue:
    """Internal signal: the action failed but the loop goes on (not stuck)."""
