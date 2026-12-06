"""GovernedRunner: el corazón del harness — cada acción pasa por cuatro puertas.

Idea destilada (no copiada): un runner agéntico sin gobernanza es un bucle
con permisos. Aquí cada acción del agente atraviesa, en este orden y de
forma fail-closed:

1. POLÍTICA  — PolicyEngine.evaluate decide ALLOW / DENY / REQUIRE_APPROVAL.
   DENY y REQUIRE_APPROVAL cortan ANTES de ejecutar (nunca se ejecuta "por
   si acaso"): la decisión queda registrada y la excepción se propaga.
2. PRESUPUESTO — BudgetGuard.check_or_raise en el borde del bucle. Un cap
   rebasado detiene el run; no existe el "continuar con deuda".
3. CONTRATO — allows_effect / allows_tool son fail-closed: lo no listado
   está prohibido. El presupuesto del contrato se chequea además del
   presupuesto global (doble ledger: el del run y el comprometido).
4. EJECUCIÓN — el agente ejecuta; el resultado se publica en el bus.

Además, un detector de stuck evita el bucle infinito "caritativo":
racha de N fallos consecutivos (default 5) o ratio de fallo >= 0.8 en una
ventana deslizante de 20 acciones cortan el run con StuckRunError.

Diseño de propagación: las detenciones gobernadas (PolicyDeniedAction,
BudgetExceeded, ContractDeniedError, StuckRunError) NUNCA se tragan — se
publican en el bus y se propagan al llamador. RunResult describe solo el
camino de éxito (o el stop explícito con stop_on_error=True).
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
# Excepciones del runner (todas se propagan; ninguna se traga)
# ---------------------------------------------------------------------------

class RunError(Exception):
    """Base de las detenciones gobernadas del runner."""


class PolicyDeniedAction(RunError):
    """La política negó la acción (DENY o REQUIRE_APPROVAL sin aprobación)."""

    def __init__(self, tool: str, rule_name: str, decision: str):
        self.tool = tool
        self.rule_name = rule_name
        self.decision = decision
        super().__init__(
            f"Policy denied action '{tool}' (rule={rule_name}, decision={decision})"
        )


class ContractDeniedError(RunError):
    """El contrato no permite el efecto o la herramienta de la acción."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


class StuckRunError(RunError):
    """El run está estancado: racha de fallos o ratio alto en ventana."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(f"Stuck run: {reason}")


# ---------------------------------------------------------------------------
# Modelos
# ---------------------------------------------------------------------------

@dataclass
class AgentAction:
    """Una intención de acción del agente, antes de ser gobernada.

    `tool` es el nombre de la herramienta; `effect` la clase de efecto
    (read/write/delete/network...) que el contrato permite o prohíbe;
    `estimated_cost_usd` el coste esperado que el runner contabiliza al
    ejecutarla con éxito.
    """

    tool: str
    effect: str
    params: dict = field(default_factory=dict)
    estimated_cost_usd: float = 0.0


@dataclass
class RunResult:
    """Resultado de un run gobernado completado.

    `steps_used` y `cost_usd` son deltas del ledger del run (lo consumido
    durante ESTE run), no totales absolutos: así el runner es reutilizable
    sobre un BudgetGuard compartido.
    """

    success: bool
    output: Any = None
    steps_used: int = 0
    cost_usd: float = 0.0
    error: str | None = None


class Agent(Protocol):
    """Contrato mínimo de un agente gobernado.

    `step` devuelve la próxima acción (o None para terminar el bucle);
    `execute` la ejecuta de verdad. El runner NUNCA ejecuta sin pasar las
    cuatro puertas: el agente expresa intenciones, el harness las gobierna.
    """

    agent_id: str

    def step(self, context: dict) -> AgentAction | None:
        ...

    def execute(self, action: AgentAction, context: dict) -> Any:
        ...


class StuckDetector:
    """Detecta runs estancados con dos reglas independientes.

    1. Rachas: N fallos consecutivos (default 5). Un éxito reinicia la racha.
    2. Ventana deslizante: >= `failure_ratio` de fallos (default 0.8) en las
       últimas `window` acciones (default 20), solo cuando la ventana está
       llena — así un arranque malo no dispara antes de tiempo.

    Cualquiera de las dos dispara StuckRunError en el runner.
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
# El runner
# ---------------------------------------------------------------------------

class GovernedRunner:
    """Ejecuta un agente bajo contrato: policy + budget + bus + audit.

    Uso::

        runner = GovernedRunner(policy, budget, bus)
        result = runner.run(agent, contract, context={"topic": "x"})

    Parámetros de stuck (defaults del diseño): `max_consecutive_failures=5`,
    `failure_window=20`, `failure_ratio=0.8`. Con `stop_on_error=True`, un
    fallo de ejecución devuelve RunResult(success=False) en vez de dejar que
    el agente reintente; las detenciones gobernadas se propagan siempre.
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

    # -- API pública ------------------------------------------------------

    def run(self, agent: Agent, contract: Contract, context: dict | None = None) -> RunResult:
        """Ejecuta el bucle gobernado hasta que el agente se queda sin acciones.

        Fail-closed en cada frontera: contrato no ACTIVE, política DENY,
        presupuesto rebasado o run estancado propagan su excepción tras
        dejar rastro en el bus (y en el audit si está adjunto).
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

        # Chequeo final fail-closed: el último coste pudo rebasar un cap, y
        # el presupuesto comprometido del contrato manda tanto como el global.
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

    # -- puertas por acción --------------------------------------------------

    def _gate_and_execute(
        self,
        agent: Agent,
        action: AgentAction,
        contract: Contract,
        context: dict,
        index: int,
        detector: StuckDetector,
    ) -> Any:
        """Aplica las cuatro puertas y ejecuta. Lanza (nunca traga) las detenciones."""
        gate_ctx = {
            **context,
            "action": action.tool,
            "tool": action.tool,
            "effect": action.effect,
            "params": action.params,
        }

        # -- puerta 1: política ------------------------------------------
        decision = self.policy.evaluate(action.tool, gate_ctx)
        if decision.action is Action.DENY:
            self._fail_event(agent, action, index, "policy_denied", rule=decision.rule_name)
            self._audit(agent, action, decision.rule_name, "DENY", "denied")
            raise PolicyDeniedAction(action.tool, decision.rule_name, "DENY")
        if decision.action is Action.REQUIRE_APPROVAL:
            # Fail-closed: sin aprobación explícita adjunta, la acción no pasa.
            self._fail_event(agent, action, index, "approval_required", rule=decision.rule_name)
            self._audit(agent, action, decision.rule_name, "REQUIRE_APPROVAL", "denied")
            raise PolicyDeniedAction(action.tool, decision.rule_name, "REQUIRE_APPROVAL")

        # -- puerta 2: presupuesto del run ---------------------------------
        try:
            self.budget.check_or_raise()
        except BudgetExceeded as exc:
            self._fail_event(agent, action, index, "budget_exceeded", error=exc.reason)
            self.bus.publish(actor="runner", type="run.budget_exceeded", payload={
                "reason": exc.reason,
            })
            raise

        # -- presupuesto comprometido del contrato (segundo ledger) ---------
        if not contract.check_budget(self.budget.consumed_usd, self.budget.consumed_steps):
            reason = (
                f"contract budget exceeded: {self.budget.consumed_usd:.4f}/"
                f"{contract.budget_usd:.4f} usd, "
                f"{self.budget.consumed_steps}/{contract.budget_steps} steps"
            )
            self._fail_event(agent, action, index, "contract_budget_exceeded", error=reason)
            self.bus.publish(actor="runner", type="run.budget_exceeded", payload={"reason": reason})
            raise BudgetExceeded(reason, self.budget.consumed_usd, contract.budget_usd)

        # -- puerta 3: contrato fail-closed (efecto y herramienta) ----------
        if not contract.allows_effect(action.effect):
            self._fail_event(agent, action, index, "effect_denied")
            self._audit(agent, action, decision.rule_name, "DENY", "denied")
            raise ContractDeniedError(f"Effect '{action.effect}' not allowed by contract")
        if not contract.allows_tool(action.tool):
            self._fail_event(agent, action, index, "tool_denied")
            self._audit(agent, action, decision.rule_name, "DENY", "denied")
            raise ContractDeniedError(f"Tool '{action.tool}' not listed in contract")

        # -- puerta 4: ejecución gobernarizada ------------------------------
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
            # Los fallos también consumen cómputo: se contabilizan como paso.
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

        # Éxito: contabiliza coste y paso, y re-chequea el cap tras anotar.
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
        """Registra el bundle MAEB mínimo de la acción (si hay audit adjunto)."""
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
    """Señal interna: stop_on_error detuvo el run; lleva el error."""

    def __init__(self, error: str):
        self.error = error


class _Continue:
    """Señal interna: la acción falló pero el bucle continúa (no stuck)."""
