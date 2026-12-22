"""A run that hits its spending cap and stops.

The agent plans five calls at $0.02 each under a $0.05 cap. The third call takes the
total to $0.06, so the run stops there. A cap is a stop line and not a prediction:
the real cost is known only after a call, so a run can go over by one action.

    python examples/03_budget_exhausted.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from scripted_agent import ScriptedAgent

from warden.core.bus import EventBus
from warden.core.contracts import Contract
from warden.core.policy import Action, PolicyEngine, PolicyRule
from warden.core.runner import AgentAction, GovernedRunner
from warden.governance.budget import BudgetExceeded, BudgetGuard


def main(workdir: Path) -> None:
    contract = Contract(
        purpose="Search until something turns up",
        scope="a fake search tool",
        allowed_effects=["read"],
        forbidden_effects=["write", "network"],
        budget_usd=0.05,
        budget_steps=10,
        timeout_seconds=60,
        tools=["search"],
        success_criteria=["a result was found"],
    )
    contract.activate()

    bus = EventBus(run_id="example-03", path=workdir / "events.jsonl")
    policy = PolicyEngine(default_action=Action.DENY)
    policy.add_rule(PolicyRule(
        name="allow-search", condition="action == 'search'", action=Action.ALLOW,
    ))
    budget = BudgetGuard(max_usd=0.05, max_steps=10)
    agent = ScriptedAgent(
        "agent:searcher",
        plan=[
            AgentAction("search", "read", {"page": page}, estimated_cost_usd=0.02)
            for page in range(1, 6)
        ],
        tools={"search": lambda page: f"nothing on page {page}"},
    )

    try:
        GovernedRunner(policy, budget, bus).run(agent, contract)
    except BudgetExceeded as exc:
        contract.fail()
        print(f"stopped: {exc.reason}")

    print(f"calls executed: {len(agent.executed)} of 5")
    print(f"contract: {contract.state.value}")
    print(f"last event: {bus.events()[-1].type}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
