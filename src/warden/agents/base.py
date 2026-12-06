"""Base agent: abstract layer for agentic autonomy within governed bounds.

Patrón ESAA (Explicit-Semantic-State-Action-Assay): el agente emite
intenciones (propósitos, efectos planificados) que el runner valida
antes de ejecutar. El agente NUNCA ejecuta efectos directamente.

Dataclasses y ABC stdlib-puros (no dependen de la infraestructura).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from warden.core.bus import EventBus


@dataclass
class AgentResult:
    """Resultado devuelto por un agente tras ejecutar run().

    Attributes:
        success: True si el agente completó con éxito.
        output: resultado textual/estructural del agente.
        metrics: métricas internas (cost_usd, steps, tokens, etc.).
    """

    success: bool
    output: str | Any
    metrics: dict[str, Any] = field(default_factory=dict)


class BaseAgent(ABC):
    """Clase base abstracta para agentes gobernados.

    Un agente acepta un bus de eventos opcional; a través de `intend()`
    puede emitir intenciones (efectos planificados) que el runner
    validará antes de la ejecución real (patrón ESAA).
    """

    def __init__(self, bus: EventBus | None = None) -> None:
        self._bus = bus

    @property
    def bus(self) -> EventBus | None:
        return self._bus

    def intend(self, effect: str, payload: dict[str, Any] | None = None) -> None:
        """Emitir una intención al bus para validación por el runner.

        La intención se publica como evento "intent.proposal" con
        actor=effect para que el runner pueda verificar perfiles,
        presupuesto y permisos ANTES de ejecutar el efecto real.

        Args:
            effect: nombre del efecto planeado (ej. "tool.write", "shell.exec").
            payload: parámetros del efecto (ej. {"path": "/tmp/x", "data": "hello"}).
        """
        if self._bus is not None:
            self._bus.publish(
                actor=effect,
                type="intent.proposal",
                payload=payload or {},
            )

    @abstractmethod
    def run(self, contract: Any, context: dict[str, Any]) -> AgentResult:
        """Ejecutar la tarea del agente bajo la directiva del contrato.

        Args:
            contract: contrato que define scope, presupuesto y criterios de éxito.
            context: datos del entorno (archivos, estado, estado anterior).

        Returns:
            AgentResult con el resultado y métricas del agente.
        """