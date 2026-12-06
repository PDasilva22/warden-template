"""Tests for BaseAgent ABC + AgentResult dataclass.

El agente NUNCA ejecuta efectos directamente: emite intenciones que
el runner valida (patrón ESAA: intentos -> validación -> ejecución).
"""

import pytest

from warden.agents.base import AgentResult, BaseAgent


class TestAgentResult:
    def test_fields(self):
        r = AgentResult(success=True, output="done", metrics={"cost_usd": 0.1})
        assert r.success is True
        assert r.output == "done"
        assert r.metrics == {"cost_usd": 0.1}

    def test_defaults(self):
        r = AgentResult(success=True, output="ok")
        assert r.metrics == {}

    def test_equality(self):
        a = AgentResult(success=True, output="x", metrics={})
        b = AgentResult(success=True, output="x", metrics={})
        assert a == b


class TestBaseAgentABC:
    def test_cannot_instantiate_abstract(self):
        with pytest.raises(TypeError):
            BaseAgent()  # type: ignore[abstract]

    def test_subclass_missing_run_raises(self):
        with pytest.raises(TypeError):
            class MyAgent(BaseAgent):  # type: ignore[valid-type]
                pass

            MyAgent()

    def test_full_subclass_works(self):
        class CounterAgent(BaseAgent):
            _count = 0

            def run(self, contract, context):
                self._count += 1
                return AgentResult(
                    success=True,
                    output=f"counter={self._count}",
                    metrics={"steps": self._count},
                )

        agent = CounterAgent()
        # Contract and context are expected by the interface but not used
        r = agent.run(contract=None, context={})
        assert r.success is True
        assert r.output == "counter=1"
        assert r.metrics["steps"] == 1

    def test_run_is_abstract_method(self):
        """Verificar que run() está marcado como abstracto (no hay body por defecto)."""
        import inspect

        assert inspect.isabstract(BaseAgent)

    def test_emits_intent_via_bus(self):
        """Un agente que acepta un bus debe poder emitir intenciones."""
        from warden.core.bus import EventBus
        import tempfile, pathlib

        with tempfile.TemporaryDirectory() as tmp:
            bus = EventBus(run_id="test", path=pathlib.Path(tmp) / "e.jsonl")
            received: list[str] = []
            bus.subscribe("intent.proposal", lambda e: received.append(e.type))

            class IntentAgent(BaseAgent):
                def run(self, contract, context):
                    self.intend("tool.write", {"path": "/tmp/x", "data": "hello"})
                    return AgentResult(success=True, output="wrote", metrics={})

            agent = IntentAgent(bus=bus)
            agent.run(contract=None, context={})
            assert len(received) == 1
            assert received[0] == "intent.proposal"

    def test_intent_uses_bus_publish(self):
        """Emitir intención debe llamar a bus.publish."""
        from warden.core.bus import EventBus
        import tempfile, pathlib

        with tempfile.TemporaryDirectory() as tmp:
            bus = EventBus(run_id="test", path=pathlib.Path(tmp) / "e.jsonl")

            class DummyAgent(BaseAgent):
                def run(self, contract, context):
                    self.intend("shell.exec", {"cmd": "ls -la"})
                    return AgentResult(success=True, output="", metrics={})

            agent = DummyAgent(bus=bus)
            agent.run(contract=None, context={})
            events = bus.events("intent.proposal")
            assert len(events) == 1
            assert events[0].actor == "shell.exec"
            assert events[0].payload == {"cmd": "ls -la"}