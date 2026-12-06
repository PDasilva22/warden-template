"""Orchestrator: hierarchical agent spawning with budget inheritance,
depth limits, retry with cost, isolation, and reservation management.

Patrón de gobernanza: el orchestrator genera (spawn) agentes hijos bajo
contrato, respetando el presupuesto del padre (fail-closed si insuficiente),
profundidad máxima (default=3), reintento con coste, aislamiento (fallo del
hijo no tumba al padre) y liberación de reserva al terminar.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from warden.agents.base import AgentResult, BaseAgent
from warden.core.bus import EventBus
from warden.core.contracts import Contract
from warden.governance.budget import BudgetGuard


class SpawnRefused(Exception):
    """Spawn rechazado por gobernanza (presupuesto o profundidad)."""


@dataclass
class SpawnParams:
    """Parámetros de spawn de un agente hijo.

    Attributes:
        budget_usd: presupuesto solicitado (USD). Si None, se hereda
            todo el presupuesto restante del padre.
        budget_steps: pasos/tokens solicitados. Si None, se hereda
            todo el presupuesto restante del padre.
        max_retries: número máximo de reintentos ante fallo.
        context: datos del entorno pasados al agente hijo.
        contract: contrato que rige al agente hijo (delegado por el runner).
    """

    budget_usd: float | None = None
    budget_steps: int | None = None
    max_retries: int = 0
    context: dict[str, Any] = field(default_factory=dict)
    contract: Contract | None = None


@dataclass
class SpawnResult:
    """Resultado de spawn: información sobre el agente hijo generado."""

    success: bool
    result: AgentResult | None
    attempts: int
    error: str | None = None


class Orchestrator:
    """Orchestrador de agentes: genera hijos con presupuesto heredado,
    profundidad, reintento y aislamiento.

    Attributes:
        guard: BudgetGuard del padre (contiene el presupuesto total).
        bus: EventBus para eventos de spawn.
        depth: profundidad actual (0 = raíz).
        max_depth: profundidad máxima permitida (default 3).
    """

    def __init__(
        self,
        guard: BudgetGuard,
        bus: EventBus | None = None,
        depth: int = 0,
        max_depth: int = 3,
    ) -> None:
        self.guard = guard
        self._bus = bus
        self.depth = depth
        self.max_depth = max_depth
        self._reserved_usd: float = 0.0
        self._reserved_steps: int = 0

    def spawn(self, child: BaseAgent, params: SpawnParams) -> SpawnResult:
        """Genera un agente hijo dentro de los límites de gobernanza.

        1. Verifica profundidad máxima (fail-closed si agotada).
        2. Verifica presupuesto heredado (fail-closed si insuficiente).
        3. Publica evento "spawn" en el bus.
        4. Reserva presupuesto (guardado interno, no al guard).
        5. Ejecuta el hijo con reintento (aísla excepciones).
        6. Libera la reserva en finally (siempre).

        Args:
            child: agente hijo a generar.
            params: parámetros de spawn (presupuesto, retries, contexto).

        Returns:
            SpawnResult con éxito, resultado, intentos y error (si aplica).

        Raises:
            SpawnRefused: si profundidad máxima o presupuesto insuficiente.
        """
        # 1. Profundidad
        if self.depth >= self.max_depth:
            raise SpawnRefused(
                f"Profundidad máxima alcanzada (depth={self.depth}, max_depth={self.max_depth})"
            )

        # 2. Presupuesto heredado (fail-closed si insuficiente)
        requested_usd = params.budget_usd or self.guard.remaining_usd()
        requested_steps = params.budget_steps or self.guard.remaining_steps()
        available_usd = self.guard.remaining_usd() - self._reserved_usd
        available_steps = self.guard.remaining_steps() - self._reserved_steps

        if requested_usd > available_usd or requested_steps > available_steps:
            raise SpawnRefused(
                f"Presupuesto insuficiente para spawn: se "
                f"pidieron ${requested_usd:.4f}/{requested_steps} "
                f"disponibles ${available_usd:.4f}/{available_steps}"
            )

        # 3. Publicar evento de spawn
        if self._bus is not None:
            self._bus.publish(
                actor="orchestrator",
                type="spawn",
                payload={
                    "depth": self.depth + 1,
                    "max_depth": self.max_depth,
                    "budget_usd": requested_usd,
                    "budget_steps": requested_steps,
                },
            )

        # 4. Reservar presupuesto
        self._reserved_usd += requested_usd
        self._reserved_steps += requested_steps

        # 5. Ejecutar con reintento (aísla excepciones)
        max_attempts = 1 + params.max_retries
        result: SpawnResult | None = None
        last_error: str | None = None

        try:
            for attempt in range(1, max_attempts + 1):
                try:
                    agent_result = child.run(contract=params.contract, context=params.context)
                    if agent_result.success:
                        result = SpawnResult(
                            success=True,
                            result=agent_result,
                            attempts=attempt,
                            error=None,
                        )
                        break
                    # Agent result indicates failure → retry
                    last_error = f"Agent returned success=False (attempt {attempt})"
                except Exception as exc:
                    last_error = str(exc)

        finally:
            # 6. Liberar reserva (siempre, incluso si falló el hijo)
            self._reserved_usd -= requested_usd
            self._reserved_steps -= requested_steps
            if result is None:
                result = SpawnResult(
                    success=False,
                    result=None,
                    attempts=max_attempts,
                    error=last_error,
                )

        return result