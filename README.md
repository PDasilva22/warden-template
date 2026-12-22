# warden-template

**A governance-first agent harness template. Fork it, put your agent inside, keep the governance.**

Most agent harnesses give you the loop and leave the governance to you. `warden-template` ships the governance layer as first-class code: executable contracts, fail-closed policy, run-scoped budgets, hash-chained audit trails, empirical gates, and a non-blocking human-in-the-loop inbox. The agent loop is a thin adapter on top: your agent needs two methods, `step()` and `execute()`.

- **Zero dependencies** to install (Python ≥ 3.10, stdlib only); provider SDKs, OpenTelemetry and MCP are optional extras
- **100% original code** — ideas distilled from the field, no copied source
- **Fork-friendly** — a template you own and edit, not a framework you import

## Quickstart

```bash
git clone https://github.com/PDasilva22/warden-template
cd warden-template
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest tests/ -q
python examples/01_governed_run.py
```

Warden is not published on PyPI. The `warden` package there is an unrelated project, so install from your checkout, extras included: `pip install -e ".[providers]"`, `".[observability]"`, `".[mcp]"` or `".[all]"`.

## Architecture

```
src/warden/
├── core/           # Event bus (hash-chained), contracts, policy, runner,
│                   # scheduler, checkpoints, taint fencing, signal inbox,
│                   # decisions, command parser, heartbeat, bounded memory
├── governance/     # Empirical gates, HITL router, sandbox policy, budget
│                   # guard, audit trail, secret management
├── observability/  # JSONL tracer, run reporter, optional OpenTelemetry
├── providers/      # OpenAI / Anthropic adapters (lazy imports, extras)
├── agents/         # Agent base, orchestrator with budget inheritance,
│                   # night-sprint fan-out
├── evaluation/     # Environment-aware scorers
├── skills/         # Skill discovery, matching and budget-capped loading
└── mcp_serve/      # MCP server (stdio): run_contract, check_budget, get_audit,
                    # backed by a harness object you provide
```

`GovernedRunner` wires together the contract, the policy, the budget, the event bus and the audit trail. The other modules are building blocks: they work on their own, and you connect the ones your agent needs.

## The governance layer

### Executable contracts
A contract answers six questions before any action runs: **why** (purpose), **where** (scope), **what may** (allowed effects/tools), **what must never** (forbidden effects), **how much** (budget, timeout), and **how we know** (success criteria). Contracts have a lifecycle (`DRAFTING → ACTIVE → PAUSED/COMPLETED/FAILED`), a content fingerprint, and fail-closed budget checks.

The runner enforces the state, effects, tools and budget. It does not enforce `scope`, `timeout_seconds`, `success_criteria` or `approval_required`: those are declared and fingerprinted, and checking them is your agent's job.

### Fail-closed policy
Ordered rules, first match wins, default `DENY`. Conditions are a whitelisted subset of Python expressions, interpreted over the AST without `eval`: no attribute access (except `.get()` on mappings), comprehensions or imports. A condition that fails to evaluate denies the action. Call `policy.attach_bus(bus)` to log every decision.

`REQUIRE_APPROVAL` stops the run in `GovernedRunner`, just like `DENY`. To collect the approval, use `HitlRouter`.

### Run-scoped budgets
A price book per model (USD per 1M tokens, conservative fallback flagged as approximate). Caps on cost, steps, and tokens, checked before and after every action. Exceeding a cap stops the run — never continue-with-debt. The cost of an action is known only once it is done, so a run can go over by at most that action.

### Hash-chained audit
Append-only JSONL with a SHA-256 hash chain (`prev_hash` per event), tamper detection on `restore()` and `verify()`, and MAEB-style audit events (delegated identity, policy verdict, pre-action hash, mediation outcome, side-effect handle, trace linkage).

The chain exposes edited, reordered or removed records in the middle of the log. By itself it cannot expose a changed or truncated tail, or a log rewritten from scratch by someone with write access: store `last_hash` out of the agent's reach and compare. To continue an existing log, call `restore()` before you publish.

### Empirical gates
Paired bootstrap with 95% confidence intervals. Validation items decide; test items only report. A change ships only if it is statistically significant and cost-positive (value per cost).

### Non-blocking HITL
A signal inbox with an effect log: after a crash, effects already recorded are not repeated, and those whose outcome is unknown are surfaced as in doubt instead of retried. Risk is classified by blast radius and reversibility — never by model confidence. Routing: `AUTO / ADVISORY / BLOCKING / ON_THE_LOOP`.

### Sandbox policy
Default-deny rules for network, filesystem and tool calls, with typed violations on the audit trail. **This is not isolation:** it runs in-process and only governs what goes through its guard. For hostile code, run it inside a container or a VM.

## Minimal example

The policy allows one thing, reading files. The agent reads a file and then tries to delete it. Nobody wrote a rule against deleting, and that is enough to stop it.

```python
import tempfile
from pathlib import Path

from warden.core.bus import EventBus
from warden.core.contracts import Contract
from warden.core.policy import Action, PolicyEngine, PolicyRule
from warden.core.runner import AgentAction, GovernedRunner, PolicyDeniedAction
from warden.governance.audit import AuditTrail
from warden.governance.budget import BudgetGuard


class MyAgent:
    agent_id = "agent:demo"

    def __init__(self):
        self.plan = iter([
            AgentAction(tool="read_file", effect="read", params={"path": "notes.txt"}),
            AgentAction(tool="delete_file", effect="delete", params={"path": "notes.txt"}),
        ])

    def step(self, context):  # what to do next: call your model here
        return next(self.plan, None)

    def execute(self, action, context):  # only called once every gate has passed
        print("executing", action.tool)


contract = Contract(
    purpose="Summarize my notes",
    scope="notes.txt",
    allowed_effects=["read"],
    forbidden_effects=["network"],
    budget_usd=2.0,
    budget_steps=50,
    timeout_seconds=600,
    tools=["read_file"],
    success_criteria=["a summary exists"],
)
contract.activate()

policy = PolicyEngine(default_action=Action.DENY)
policy.add_rule(PolicyRule(
    name="allow-reads", condition="action == 'read_file'", action=Action.ALLOW,
))

run_dir = Path(tempfile.mkdtemp())
audit = AuditTrail(run_id="demo", path=run_dir / "audit.jsonl")
runner = GovernedRunner(
    policy,
    BudgetGuard(max_usd=2.0, max_steps=50),
    EventBus(run_id="demo", path=run_dir / "events.jsonl"),
    audit,
)

try:
    runner.run(MyAgent(), contract)
except PolicyDeniedAction as denied:
    print(denied)

for event in audit.events():
    print(event.action, event.verdict)
```

```text
executing read_file
Policy denied action 'delete_file' (rule=<default>, decision=DENY)
read_file ALLOW
delete_file DENY
```

See [`examples/`](examples/) for complete walkthroughs: a full governed run, denied actions, an exhausted budget and a tampered log.

## Why these choices

- **The log is the truth, not RAM.** Every event is flushed to disk before `publish()` returns, and `restore()` rebuilds the history after a crash.
- **Fail-closed by default.** Budget overflow, invalid transitions, malformed commands, and policy errors stop the run. Governance that can be bypassed is not governance.
- **Governance overhead is measured.** The reporter counts policy checks, how many actions were gated and how long approvals took — so you can tune it, not guess it.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md), and [SECURITY.md](SECURITY.md) to report a vulnerability. Design decisions are in [docs/ADR](docs/ADR), changes in [CHANGELOG.md](CHANGELOG.md).

## License

MIT — see [LICENSE](LICENSE).

Built and dogfooded with Melian, a private governance harness by the same author.
