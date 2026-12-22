"""Four ways an action gets stopped before it executes.

A denial is an exception, not a return value the agent could ignore: the run ends
there and the refused action is on the audit trail.

    python examples/02_denied_action.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from scripted_agent import ScriptedAgent

from warden.core.bus import EventBus
from warden.core.contracts import Contract
from warden.core.policy import Action, PolicyEngine, PolicyRule
from warden.core.runner import AgentAction, GovernedRunner, RunError
from warden.governance.audit import AuditTrail
from warden.governance.budget import BudgetGuard

RULES = [
    PolicyRule(name="allow-reads", condition="action == 'read_file'", action=Action.ALLOW),
    PolicyRule(
        name="deploys-need-a-human",
        condition="action == 'deploy'",
        action=Action.REQUIRE_APPROVAL,
        approvers=["alice"],
    ),
    # Too generous on purpose: the contract below still forbids the network.
    PolicyRule(name="allow-http", condition="action == 'http_get'", action=Action.ALLOW),
    # Broken on purpose: 'size' is missing from the params, so evaluating it fails.
    PolicyRule(
        name="small-uploads",
        condition="action == 'upload' and context['params']['size'] < 1000",
        action=Action.ALLOW,
    ),
]

ATTEMPTS = {
    "no rule matches": AgentAction("delete_file", "delete", {"path": "notes.txt"}),
    "needs approval": AgentAction("deploy", "execute", {"target": "prod"}),
    "policy allows, contract forbids": AgentAction("http_get", "network", {"url": "example.com"}),
    "the rule itself fails": AgentAction("upload", "write", {"path": "notes.txt"}),
}


def main(workdir: Path) -> None:
    audit = AuditTrail(run_id="example-02", path=workdir / "audit.jsonl")
    bus = EventBus(run_id="example-02", path=workdir / "events.jsonl")
    policy = PolicyEngine(default_action=Action.DENY)
    policy.attach_bus(bus)
    for rule in RULES:
        policy.add_rule(rule)

    for label, action in ATTEMPTS.items():
        contract = Contract(
            purpose="Read some notes",
            scope="the example's working directory",
            allowed_effects=["read", "write", "execute"],
            forbidden_effects=["network"],
            budget_usd=1.0,
            budget_steps=10,
            timeout_seconds=60,
            tools=["read_file", "deploy", "http_get", "upload"],
            success_criteria=["notes were read"],
        )
        contract.activate()
        agent = ScriptedAgent("agent:eager", plan=[action], tools={})
        runner = GovernedRunner(policy, BudgetGuard(max_usd=1.0, max_steps=10), bus, audit)
        try:
            runner.run(agent, contract)
        except RunError as exc:
            contract.fail()
            print(f"{label}: {type(exc).__name__}: {exc}")
        print(f"  executed: {agent.executed}")

    print(f"denials on the audit trail: {len(audit)}, intact: {audit.verify()}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
