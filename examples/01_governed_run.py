"""A governed run from start to finish: contract, policy, budget and audit.

The agent reads a file and writes a summary. Each action goes through the policy,
the budget and the contract before it executes, and leaves a record behind.

    python examples/01_governed_run.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from scripted_agent import ScriptedAgent

from warden.core.bus import EventBus
from warden.core.contracts import Contract
from warden.core.policy import Action, PolicyEngine, PolicyRule
from warden.core.runner import AgentAction, GovernedRunner
from warden.governance.audit import AuditTrail
from warden.governance.budget import BudgetGuard


def main(workdir: Path) -> None:
    (workdir / "notes.txt").write_text("Ship the release.\nThen rest.\n", encoding="utf-8")

    # 1. Contract: what this run is for and what it may do. The person who approves
    #    it approves the fingerprint. A contract does nothing until it is activated.
    contract = Contract(
        purpose="Summarize notes.txt",
        scope="the example's working directory",
        allowed_effects=["read", "write"],
        forbidden_effects=["delete", "network"],
        budget_usd=0.10,
        budget_steps=10,
        timeout_seconds=60,
        tools=["read_file", "write_file"],
        success_criteria=["out/summary.txt exists"],
    )
    contract.activate()

    # 2. Policy: ordered rules, first match wins, and no match means DENY.
    bus = EventBus(run_id="example-01", path=workdir / "events.jsonl")
    policy = PolicyEngine(default_action=Action.DENY)
    policy.attach_bus(bus)  # record every decision
    policy.add_rule(PolicyRule(
        name="no-path-traversal",
        condition="'..' in context['params']['path']",
        action=Action.DENY,
    ))
    policy.add_rule(PolicyRule(
        name="allow-reads",
        condition="action == 'read_file'",
        action=Action.ALLOW,
    ))
    policy.add_rule(PolicyRule(
        name="write-only-to-out",
        condition="action == 'write_file' and context['params']['path'][:4] == 'out/'",
        action=Action.ALLOW,
    ))

    # 3. Budget and audit trail.
    budget = BudgetGuard(max_usd=0.10, max_steps=10)
    audit = AuditTrail(run_id="example-01", path=workdir / "audit.jsonl")

    # 4. The agent and its tools.
    def read_file(path: str) -> str:
        return (workdir / path).read_text(encoding="utf-8")

    def write_file(path: str, text: str) -> str:
        target = workdir / path
        target.parent.mkdir(exist_ok=True)
        target.write_text(text, encoding="utf-8")
        return path

    agent = ScriptedAgent(
        "agent:summarizer",
        plan=[
            AgentAction("read_file", "read", {"path": "notes.txt"}, estimated_cost_usd=0.01),
            AgentAction(
                "write_file",
                "write",
                {"path": "out/summary.txt", "text": "Release first, rest later."},
                estimated_cost_usd=0.02,
            ),
        ],
        tools={"read_file": read_file, "write_file": write_file},
    )

    result = GovernedRunner(policy, budget, bus, audit).run(agent, contract)

    # The runner does not judge success_criteria: checking them is up to you.
    if (workdir / "out/summary.txt").exists():
        contract.complete()
    else:
        contract.fail()

    print(f"contract {contract.fingerprint[:12]}: {contract.state.value}")
    print(f"output: {result.output}")
    print(f"spent: ${result.cost_usd:.2f} in {result.steps_used} steps")
    for event in audit.events():
        print(f"audit #{event.seq}: {event.action} -> {event.verdict} by {event.policy_id}")
    print(f"audit trail intact: {audit.verify()}")
    print(f"event log intact: {bus.verify_chain()} ({len(bus)} events)")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
