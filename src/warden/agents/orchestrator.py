"""Orchestrator: hierarchical agent spawning with budget inheritance,
depth limits, retry with cost, isolation, and reservation management.

Governance pattern: the orchestrator spawns child agents under contract,
respecting the parent's budget (fail-closed if insufficient), a maximum
depth (default=3), retry with cost, isolation (a failing child does not
bring down the parent) and release of the reservation when done.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from warden.agents.base import AgentResult, BaseAgent
from warden.core.bus import EventBus
from warden.core.contracts import Contract
from warden.governance.budget import BudgetGuard


class SpawnRefused(Exception):
    """Spawn refused by governance (budget or depth)."""


@dataclass
class SpawnParams:
    """Parameters for spawning a child agent.

    Attributes:
        budget_usd: requested budget (USD). If None, the parent's whole
            remaining budget is inherited.
        budget_steps: requested steps/tokens. If None, the parent's whole
            remaining budget is inherited.
        max_retries: maximum number of retries on failure.
        context: environment data passed to the child agent.
        contract: contract governing the child agent (delegated by the runner).
    """

    budget_usd: float | None = None
    budget_steps: int | None = None
    max_retries: int = 0
    context: dict[str, Any] = field(default_factory=dict)
    contract: Contract | None = None


@dataclass
class SpawnResult:
    """Spawn result: information about the child agent that was spawned."""

    success: bool
    result: AgentResult | None
    attempts: int
    error: str | None = None


class Orchestrator:
    """Agent orchestrator: spawns children with inherited budget, depth
    limit, retries and isolation.

    Attributes:
        guard: the parent's BudgetGuard (holds the total budget).
        bus: EventBus for spawn events.
        depth: current depth (0 = root).
        max_depth: maximum allowed depth (default 3).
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
        """Spawn a child agent within the governance limits.

        1. Check the maximum depth (fail-closed if exhausted).
        2. Check the inherited budget (fail-closed if insufficient).
        3. Publish a "spawn" event on the bus.
        4. Reserve budget (tracked internally, not in the guard).
        5. Run the child with retries (isolates exceptions).
        6. Release the reservation in finally (always).

        Args:
            child: child agent to spawn.
            params: spawn parameters (budget, retries, context).

        Returns:
            SpawnResult with success, result, attempts and error (if any).

        Raises:
            SpawnRefused: if the maximum depth is reached or the budget is insufficient.
        """
        # 1. Depth
        if self.depth >= self.max_depth:
            raise SpawnRefused(
                f"Maximum depth reached (depth={self.depth}, max_depth={self.max_depth})"
            )

        # 2. Inherited budget (fail-closed if insufficient)
        requested_usd = params.budget_usd or self.guard.remaining_usd()
        requested_steps = params.budget_steps or self.guard.remaining_steps()
        available_usd = self.guard.remaining_usd() - self._reserved_usd
        available_steps = self.guard.remaining_steps() - self._reserved_steps

        if requested_usd > available_usd or requested_steps > available_steps:
            raise SpawnRefused(
                f"Insufficient budget for spawn: "
                f"requested ${requested_usd:.4f}/{requested_steps} "
                f"available ${available_usd:.4f}/{available_steps}"
            )

        # 3. Publish the spawn event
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

        # 4. Reserve budget
        self._reserved_usd += requested_usd
        self._reserved_steps += requested_steps

        # 5. Run with retries (isolates exceptions)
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
            # 6. Release the reservation (always, even if the child failed)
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