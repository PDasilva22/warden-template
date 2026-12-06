"""Tests del GovernedRunner: el corazón que integra policy + budget + bus + audit.

Cada acción del agente atraviesa las mismas puertas fail-closed, en orden:
política -> presupuesto -> contrato -> ejecución. El bus registra
action.started / action.completed / action.failed, y el detector de stuck
corta el run ante rachas de fallos consecutivos o ratio alto de fallo en
ventana deslizante. Las detenciones gobernadas se propagan: nunca se tragan.
"""

import pytest

from warden.core.bus import EventBus
from warden.core.contracts import Contract, ContractError
from warden.core.policy import Action, PolicyEngine, PolicyRule
from warden.core.runner import (
    AgentAction,
    ContractDeniedError,
    GovernedRunner,
    PolicyDeniedAction,
    RunResult,
    StuckRunError,
)
from warden.governance.audit import AuditTrail
from warden.governance.budget import BudgetExceeded, BudgetGuard, PriceBook


class ScriptedAgent:
    """Agente de prueba: emite una secuencia fija de acciones.

    `fail_tools` fuerza excepciones en execute() para probar la contabilidad
    de fallos y el detector de stuck; `step_error` hace fallar step().
    """

    def __init__(self, actions, fail_tools=(), step_error=None):
        self.agent_id = "agent-scripted"
        self.actions = list(actions)
        self.fail_tools = set(fail_tools)
        self.step_error = step_error
        self.executed = []
        self.contexts = []

    def step(self, context):
        if self.step_error is not None:
            raise self.step_error
        if not self.actions:
            return None
        return self.actions.pop(0)

    def execute(self, action, context):
        self.executed.append(action.tool)
        self.contexts.append(dict(context))
        if action.tool in self.fail_tools:
            raise RuntimeError(f"boom:{action.tool}")
        return f"result:{action.tool}"


def make_contract(**overrides):
    fields = dict(
        purpose="investigar un tema",
        scope="solo lectura dentro del repo",
        allowed_effects=["read"],
        forbidden_effects=["delete", "network"],
        budget_usd=10.0,
        budget_steps=100,
        timeout_seconds=60,
        tools=["read_file", "search", "summarize"],
        success_criteria=["informe generado"],
    )
    fields.update(overrides)
    return Contract(**fields)


def act(tool, effect="read", cost=0.0, **params):
    return AgentAction(tool=tool, effect=effect, params=params, estimated_cost_usd=cost)


def allow_all_policy():
    return PolicyEngine(default_action=Action.ALLOW)


@pytest.fixture
def contract():
    c = make_contract()
    c.activate()
    return c


@pytest.fixture
def bus(tmp_path):
    return EventBus(run_id="run-runner", path=tmp_path / "events.jsonl")


@pytest.fixture
def policy():
    engine = PolicyEngine(default_action=Action.DENY)
    engine.add_rule(PolicyRule(condition="True", action=Action.ALLOW, name="allow-all"))
    return engine


@pytest.fixture
def budget():
    return BudgetGuard(max_usd=10.0, max_steps=100)


class TestHappyPath:
    def test_run_completes_and_returns_result(self, policy, budget, bus, contract):
        runner = GovernedRunner(policy, budget, bus)
        agent = ScriptedAgent([act("read_file"), act("search")])
        result = runner.run(agent, contract, context={"topic": "x"})
        assert isinstance(result, RunResult)
        assert result.success is True
        assert result.error is None
        assert result.output == "result:search"
        assert result.steps_used == 2
        assert result.cost_usd == pytest.approx(0.0)

    def test_costs_and_steps_accounted(self, policy, budget, bus, contract):
        runner = GovernedRunner(policy, budget, bus)
        agent = ScriptedAgent([act("read_file", cost=0.25), act("search", cost=0.25)])
        result = runner.run(agent, contract)
        assert result.cost_usd == pytest.approx(0.5)
        assert result.steps_used == 2
        assert budget.consumed_usd == pytest.approx(0.5)
        assert budget.consumed_steps == 2

    def test_bus_records_started_and_completed(self, policy, budget, bus, contract):
        runner = GovernedRunner(policy, budget, bus)
        agent = ScriptedAgent([act("read_file"), act("search")])
        runner.run(agent, contract)
        types = [e.type for e in bus.events() if e.type.startswith("action.")]
        assert types == [
            "action.started", "action.completed",
            "action.started", "action.completed",
        ]

    def test_context_flows_to_agent(self, policy, budget, bus, contract):
        runner = GovernedRunner(policy, budget, bus)
        agent = ScriptedAgent([act("read_file")])
        runner.run(agent, contract, context={"topic": "x"})
        assert agent.contexts[0]["topic"] == "x"

    def test_run_completed_event_published(self, policy, budget, bus, contract):
        runner = GovernedRunner(policy, budget, bus)
        agent = ScriptedAgent([act("read_file")])
        runner.run(agent, contract)
        done = bus.events("run.completed")
        assert len(done) == 1
        assert done[0].payload["steps_used"] == 1
        assert done[0].payload["success"] is True


class TestPolicyGate:
    def test_default_deny_raises_policy_denied(self, bus, budget, contract):
        engine = PolicyEngine(default_action=Action.DENY)  # sin reglas: todo DENY
        runner = GovernedRunner(engine, budget, bus)
        agent = ScriptedAgent([act("read_file")])
        with pytest.raises(PolicyDeniedAction):
            runner.run(agent, contract)
        assert agent.executed == []
        failed = bus.events("action.failed")
        assert len(failed) == 1
        assert failed[0].payload["reason"] == "policy_denied"

    def test_rule_selectivity(self, policy, budget, bus, contract):
        engine = PolicyEngine(default_action=Action.DENY)
        engine.add_rule(PolicyRule(
            condition="context['tool'] == 'read_file'",
            action=Action.ALLOW,
            name="only-reads",
        ))
        runner = GovernedRunner(engine, budget, bus)
        agent = ScriptedAgent([act("read_file"), act("summarize")])
        with pytest.raises(PolicyDeniedAction):
            runner.run(agent, contract)
        assert agent.executed == ["read_file"]

    def test_require_approval_is_fail_closed(self, bus, budget, contract):
        engine = PolicyEngine(default_action=Action.ALLOW)
        engine.add_rule(PolicyRule(
            condition="context['tool'] == 'danger'",
            action=Action.REQUIRE_APPROVAL,
            approvers=["human-1"],
            name="need-approval",
        ))
        runner = GovernedRunner(engine, budget, bus)
        agent = ScriptedAgent([act("danger")])
        with pytest.raises(PolicyDeniedAction):
            runner.run(agent, contract)
        assert agent.executed == []
        assert bus.events("action.failed")[0].payload["reason"] == "approval_required"


class TestBudgetGate:
    def test_usd_over_cap_raises_budget_exceeded(self, contract, bus):
        guard = BudgetGuard(max_usd=1.0, max_steps=100)
        guard.record_usage("m", 1_000_000, 0, PriceBook(prices={"m": {"input": 3.0, "output": 0}}))
        runner = GovernedRunner(allow_all_policy(), guard, bus)
        agent = ScriptedAgent([act("read_file")])
        with pytest.raises(BudgetExceeded):
            runner.run(agent, contract)
        assert agent.executed == []
        assert bus.events("action.failed")[0].payload["reason"] == "budget_exceeded"

    def test_steps_over_cap_raises(self, contract, bus):
        guard = BudgetGuard(max_usd=10.0, max_steps=2)
        guard.record_step()
        guard.record_step()
        guard.record_step()
        runner = GovernedRunner(allow_all_policy(), guard, bus)
        agent = ScriptedAgent([act("read_file")])
        with pytest.raises(BudgetExceeded):
            runner.run(agent, contract)
        assert agent.executed == []

    def test_contract_budget_is_enforced(self, budget, bus):
        small = make_contract(budget_usd=0.5)
        small.activate()
        runner = GovernedRunner(allow_all_policy(), budget, bus)
        agent = ScriptedAgent([
            act("read_file", cost=0.3),
            act("search", cost=0.3),
            act("summarize", cost=0.3),
        ])
        with pytest.raises(BudgetExceeded):
            runner.run(agent, small)
        # las dos primeras pasaron; la tercera fue cortada por el contrato
        assert agent.executed == ["read_file", "search"]

    def test_contract_budget_violation_at_end_raises(self, budget, bus):
        small = make_contract(budget_usd=0.5)
        small.activate()
        runner = GovernedRunner(allow_all_policy(), budget, bus)
        agent = ScriptedAgent([act("read_file", cost=0.6)])
        with pytest.raises(BudgetExceeded):
            runner.run(agent, small)


class TestContractGate:
    def test_forbidden_effect_denied(self, policy, budget, bus, contract):
        runner = GovernedRunner(policy, budget, bus)
        agent = ScriptedAgent([act("read_file", effect="delete")])
        with pytest.raises(ContractDeniedError):
            runner.run(agent, contract)
        assert agent.executed == []
        assert bus.events("action.failed")[0].payload["reason"] == "effect_denied"

    def test_unlisted_tool_denied(self, policy, budget, bus, contract):
        runner = GovernedRunner(policy, budget, bus)
        agent = ScriptedAgent([act("rm_rf")])
        with pytest.raises(ContractDeniedError):
            runner.run(agent, contract)
        assert agent.executed == []
        assert bus.events("action.failed")[0].payload["reason"] == "tool_denied"

    def test_non_active_contract_rejected(self, policy, budget, bus):
        runner = GovernedRunner(policy, budget, bus)
        agent = ScriptedAgent([act("read_file")])
        drafting = make_contract()  # state = DRAFTING
        with pytest.raises(ContractError):
            runner.run(agent, drafting)
        assert agent.executed == []


class TestStuckDetection:
    def test_consecutive_failures_raise_stuck(self, policy, budget, bus, contract):
        runner = GovernedRunner(policy, budget, bus)  # defaults: racha de 5
        agent = ScriptedAgent([act("read_file")] * 6, fail_tools={"read_file"})
        with pytest.raises(StuckRunError):
            runner.run(agent, contract)
        assert len(agent.executed) == 5  # el 6º nunca se ejecuta
        assert len(bus.events("action.failed")) == 5

    def test_failure_ratio_window_raises(self, policy, budget, bus, contract):
        runner = GovernedRunner(
            policy, budget, bus,
            failure_window=5, failure_ratio=0.8, max_consecutive_failures=99,
        )
        agent = ScriptedAgent([
            act("read_file"), act("read_file"), act("search"),
            act("read_file"), act("read_file"),
        ])
        # F F S F F -> 4/5 = 0.8 en la ventana llena
        agent.fail_tools = {"read_file"}
        with pytest.raises(StuckRunError):
            runner.run(agent, contract)
        assert len(agent.executed) == 5

    def test_interleaved_failures_do_not_trigger(self, policy, budget, bus, contract):
        runner = GovernedRunner(policy, budget, bus)
        agent = ScriptedAgent(
            [act("read_file"), act("search")] * 3,
            fail_tools={"read_file"},
        )
        result = runner.run(agent, contract)
        assert result.success is True
        assert len(agent.executed) == 6

    def test_stuck_event_published(self, policy, budget, bus, contract):
        runner = GovernedRunner(policy, budget, bus)
        agent = ScriptedAgent([act("read_file")] * 5, fail_tools={"read_file"})
        with pytest.raises(StuckRunError):
            runner.run(agent, contract)
        assert len(bus.events("run.stuck")) == 1


class TestStopOnError:
    def test_stop_on_error_returns_failed_result(self, policy, budget, bus, contract):
        runner = GovernedRunner(policy, budget, bus, stop_on_error=True)
        agent = ScriptedAgent([act("read_file"), act("search")], fail_tools={"read_file"})
        result = runner.run(agent, contract)
        assert result.success is False
        assert result.error is not None and "boom" in result.error
        assert result.steps_used == 1
        assert len(agent.executed) == 1


class TestAuditIntegration:
    def test_every_action_logged(self, policy, budget, bus, contract, tmp_path):
        trail = AuditTrail(run_id="run-runner", path=tmp_path / "audit.jsonl")
        runner = GovernedRunner(policy, budget, bus, audit=trail)
        agent = ScriptedAgent([act("read_file"), act("search")])
        runner.run(agent, contract)
        assert len(trail) == 2
        assert all(e.verdict == "ALLOW" for e in trail.events())
        assert trail.verify() is True

    def test_denied_action_logged(self, budget, bus, contract, tmp_path):
        trail = AuditTrail(run_id="run-runner", path=tmp_path / "audit.jsonl")
        engine = PolicyEngine(default_action=Action.DENY)
        runner = GovernedRunner(engine, budget, bus, audit=trail)
        agent = ScriptedAgent([act("read_file")])
        with pytest.raises(PolicyDeniedAction):
            runner.run(agent, contract)
        events = trail.events()
        assert len(events) == 1
        assert events[0].verdict == "DENY"
        assert events[0].mediation == "denied"


class TestExceptionPropagation:
    def test_step_error_propagates(self, policy, budget, bus, contract):
        runner = GovernedRunner(policy, budget, bus)
        err = RuntimeError("step exploded")
        agent = ScriptedAgent([], step_error=err)
        with pytest.raises(RuntimeError, match="step exploded"):
            runner.run(agent, contract)
