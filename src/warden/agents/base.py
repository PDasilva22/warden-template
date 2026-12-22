"""Base agent: abstract layer for agentic autonomy within governed bounds.

ESAA pattern (Explicit-Semantic-State-Action-Assay): the agent emits
intentions (purposes, planned effects) that the runner validates before
executing them. The agent NEVER executes effects directly.

Pure stdlib dataclasses and ABCs (no dependency on the infrastructure).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from warden.core.bus import EventBus


@dataclass
class AgentResult:
    """Result returned by an agent after run().

    Attributes:
        success: True if the agent completed successfully.
        output: the agent's textual/structured result.
        metrics: internal metrics (cost_usd, steps, tokens, etc.).
    """

    success: bool
    output: str | Any
    metrics: dict[str, Any] = field(default_factory=dict)


class BaseAgent(ABC):
    """Abstract base class for governed agents.

    An agent accepts an optional event bus; through `intend()` it can emit
    intentions (planned effects) that the runner will validate before the
    real execution (ESAA pattern).
    """

    def __init__(self, bus: EventBus | None = None) -> None:
        self._bus = bus

    @property
    def bus(self) -> EventBus | None:
        return self._bus

    def intend(self, effect: str, payload: dict[str, Any] | None = None) -> None:
        """Emit an intention to the bus for the runner to validate.

        The intention is published as an "intent.proposal" event with
        actor=effect so that the runner can check profiles, budget and
        permissions BEFORE executing the real effect.

        Args:
            effect: name of the planned effect (e.g. "tool.write", "shell.exec").
            payload: effect parameters (e.g. {"path": "/tmp/x", "data": "hello"}).
        """
        if self._bus is not None:
            self._bus.publish(
                actor=effect,
                type="intent.proposal",
                payload=payload or {},
            )

    @abstractmethod
    def run(self, contract: Any, context: dict[str, Any]) -> AgentResult:
        """Run the agent's task under the direction of the contract.

        Args:
            contract: contract defining scope, budget and success criteria.
            context: data from the environment (files, state, previous state).

        Returns:
            AgentResult with the agent's result and metrics.
        """