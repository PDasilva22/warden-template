"""A stand-in for your agent: it replays a fixed list of actions.

A real agent would call a model inside `step()` to decide what to do next. The
runner only needs these two methods, so everything the examples show about
governance stays the same when you swap this class for yours.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from warden.core.runner import AgentAction


class ScriptedAgent:
    def __init__(
        self,
        agent_id: str,
        plan: list[AgentAction],
        tools: dict[str, Callable[..., Any]],
    ) -> None:
        self.agent_id = agent_id
        self.executed: list[str] = []
        self._plan = iter(plan)
        self._tools = tools

    def step(self, context: dict) -> AgentAction | None:
        """Say what to do next. None ends the run."""
        return next(self._plan, None)

    def execute(self, action: AgentAction, context: dict) -> Any:
        """Do it. The runner calls this only after every gate has passed."""
        self.executed.append(action.tool)
        return self._tools[action.tool](**action.params)
