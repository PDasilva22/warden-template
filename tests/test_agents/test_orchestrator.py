"""Tests for Orchestrator: spawn, budget inheritance, depth, retry, isolation, release."""

import tempfile
from pathlib import Path

import pytest

from warden.agents.base import AgentResult, BaseAgent
from warden.agents.orchestrator import (
    Orchestrator,
    SpawnParams,
    SpawnResult,
    SpawnRefused,
)
from warden.core.bus import EventBus
from warden.governance.budget import BudgetGuard


class _DummyAgent(BaseAgent):
    """Agente ficticio que retorna un resultado predefinido."""

    def __init__(self, result: AgentResult, should_fail: bool = False) -> None:
        self.result = result
        self._should_fail = should_fail
        self.call_count = 0

    def run(self, contract, context):
        self.call_count += 1
        if self._should_fail:
            raise RuntimeError("fallo simulado")
        return self.result


class TestSpawnParams:
    def test_defaults(self):
        sp = SpawnParams()
        assert sp.budget_usd is None
        assert sp.budget_steps is None
        assert sp.max_retries == 0
        assert sp.context == {}


class TestSpawnRefused:
    def test_message(self):
        msg = "sin presupuesto"
        err = SpawnRefused(msg)
        assert str(err) == msg


class TestOrchestrator:
    def _make_orchestrator(self, guard: BudgetGuard, depth: int = 0, bus=None) -> Orchestrator:
        return Orchestrator(guard=guard, bus=bus, depth=depth)

    def test_spawn_succeeds(self):
        guard = BudgetGuard(max_usd=10.0, max_steps=100)
        agent = _DummyAgent(
            AgentResult(success=True, output="result", metrics={"cost_usd": 0.5})
        )
        orch = self._make_orchestrator(guard)

        sp = SpawnParams(budget_usd=0.5, budget_steps=1)
        result = orch.spawn(agent, sp)

        assert isinstance(result, SpawnResult)
        assert result.success is True
        assert result.result.output == "result"

    def test_spawn_increments_attempts(self):
        guard = BudgetGuard(max_usd=10.0, max_steps=100)
        agent = _DummyAgent(
            AgentResult(success=True, output="ok", metrics={}), should_fail=False
        )
        orch = self._make_orchestrator(guard)

        sp = SpawnParams(budget_usd=0.5, budget_steps=1, max_retries=0)
        r = orch.spawn(agent, sp)
        assert r.attempts == 1

    def test_spawn_refused_budget_insufficient(self):
        """fail-closed: si el presupuesto del padre no alcanza, spawn se niega."""
        guard = BudgetGuard(max_usd=0.2, max_steps=10)
        orch = self._make_orchestrator(guard)
        agent = _DummyAgent(
            AgentResult(success=True, output="ok", metrics={})
        )
        # Pedimos 5 USD cuando el padre solo tiene 0.2
        with pytest.raises(SpawnRefused, match="(?i)presupuesto insuficiente"):
            orch.spawn(agent, SpawnParams(budget_usd=5.0, budget_steps=10))

    def test_spawn_refused_depth_exceeded(self):
        """spawn en profundidad > max_depth (default=3) se niega."""
        guard = BudgetGuard(max_usd=10.0, max_steps=100)
        orch = self._make_orchestrator(guard, depth=3)
        agent = _DummyAgent(
            AgentResult(success=True, output="ok", metrics={})
        )
        with pytest.raises(SpawnRefused, match="(?i)profundidad"):
            orch.spawn(agent, SpawnParams(budget_usd=1.0, budget_steps=1))

    def test_isolation_child_fails(self):
        """Fallo del hijo no tumba al padre: captura la excepción."""
        guard = BudgetGuard(max_usd=10.0, max_steps=100)
        agent = _DummyAgent(
            AgentResult(success=True, output="ok", metrics={}), should_fail=True
        )
        orch = self._make_orchestrator(guard)
        result = orch.spawn(agent, SpawnParams(budget_usd=0.5, budget_steps=1))
        assert result.success is False
        assert result.error == "fallo simulado"

    def test_isolation_exception_in_output(self):
        """Exception en el output del hijo no tumba al padre (atributo no serializable)."""
        guard = BudgetGuard(max_usd=10.0, max_steps=100)

        class BrokenAgent(BaseAgent):
            def run(self, contract, context):
                raise ValueError("rotura total")

        agent = BrokenAgent()
        orch = self._make_orchestrator(guard)
        result = orch.spawn(agent, SpawnParams(budget_usd=0.5, budget_steps=1))
        assert result.success is False
        assert "rotura total" in result.error

    def test_retry_fails_all(self):
        """Si max_retries=1 y el agente falla siempre, attempts=2 y success=False."""
        guard = BudgetGuard(max_usd=10.0, max_steps=100)
        agent = _DummyAgent(
            AgentResult(success=True, output="ok", metrics={}), should_fail=True
        )
        orch = self._make_orchestrator(guard)
        result = orch.spawn(agent, SpawnParams(budget_usd=1.0, budget_steps=10, max_retries=1))
        assert result.success is False
        assert result.attempts == 2  # 1 intento + 1 reintentos

    def test_retry_succeeds_enough(self):
        """Agente que falla una vez, luego succeed: attempts=2, success=True."""
        guard = BudgetGuard(max_usd=10.0, max_steps=100)

        class FlakyAgent(BaseAgent):
            _call_count = 0

            def run(self, contract, context):
                self._call_count += 1
                if self._call_count < 2:
                    raise RuntimeError("primera vez no")
                return AgentResult(success=True, output="ok after retry", metrics={})

        agent = FlakyAgent()
        orch = self._make_orchestrator(guard)
        result = orch.spawn(agent, SpawnParams(budget_usd=0.5, budget_steps=10, max_retries=2))
        assert result.success is True
        assert result.result.output == "ok after retry"
        assert result.attempts == 2

    def test_reservation_released_on_success(self):
        """Reserva liberada al terminar (guard.consumed_steps no aumenta para reserva no usada)."""
        guard = BudgetGuard(max_usd=10.0, max_steps=100)
        agent = _DummyAgent(
            AgentResult(success=True, output="ok", metrics={}), should_fail=False
        )
        orch = self._make_orchestrator(guard)
        before_steps = guard.consumed_steps

        orch.spawn(agent, SpawnParams(budget_usd=0.5, budget_steps=50))
        # La reserva se libera: consumed_steps no debería haber aumentado
        # (solo se registran intentos reales, no la reserva).
        assert guard.consumed_steps == before_steps

    def test_reservation_released_on_failure(self):
        """Reserva liberada aunque el hijo falle (finally)."""
        guard = BudgetGuard(max_usd=10.0, max_steps=100)
        agent = _DummyAgent(
            AgentResult(success=True, output="ok", metrics={}), should_fail=True
        )
        orch = self._make_orchestrator(guard)
        before_steps = guard.consumed_steps
        orch.spawn(agent, SpawnParams(budget_usd=0.5, budget_steps=50))
        # Reserva liberada; consumed_steps = before_steps
        assert guard.consumed_steps == before_steps

    def test_max_depth_3_default(self):
        """Orchestrator por defecto tiene max_depth=3."""
        guard = BudgetGuard(max_usd=10.0, max_steps=100)
        orch = self._make_orchestrator(guard)
        assert orch.max_depth == 3

    def test_spawn_injects_bus_event(self):
        """spawn debe publicar evento de intento en el bus."""
        with tempfile.TemporaryDirectory() as tmp:
            bus = EventBus(run_id="test", path=Path(tmp) / "bus.jsonl")
            guard = BudgetGuard(max_usd=10.0, max_steps=100)
            orch = Orchestrator(guard=guard, bus=bus, depth=0)
            agent = _DummyAgent(AgentResult(success=True, output="ok", metrics={}))
            orch.spawn(agent, SpawnParams(budget_usd=0.1, budget_steps=1))
            events = bus.events("spawn")
            assert len(events) == 1
            assert events[0].payload["depth"] == 1