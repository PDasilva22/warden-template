# warden-template

**A governance-first agent harness template. Fork it, put your agent inside, keep the governance.**

Most agent harnesses give you the loop and leave the governance to you. `warden-template` ships the governance layer as first-class code: executable contracts, fail-closed policy, run-scoped budgets, hash-chained audit trails, empirical gates, and a non-blocking human-in-the-loop inbox. The agent loop is a thin adapter on top.

- **Zero dependencies** in the core (Python ≥ 3.10, stdlib only)
- **100% original code** — ideas distilled from the field, no copied source
- **Fork-friendly** — the harness never blocks your agent; it governs it

## Quickstart

```bash
git clone https://github.com/PDasilva22/warden-template
cd warden-template
pip install -e ".[dev]"
pytest tests/ -q
```

## Architecture

```
src/warden/
├── core/           # Event bus (hash-chained), contracts, policy, runner,
│                   # scheduler, checkpoints, taint fencing, signals, decisions
├── governance/     # Empirical gates, HITL router, sandbox, budget guard,
│                   # audit trail, secret management
├── observability/  # JSONL tracer, run reporter, optional OpenTelemetry
├── providers/      # OpenAI / Anthropic adapters (lazy imports, extras)
├── agents/         # Agent base, orchestrator with budget inheritance,
│                   # night-sprint fan-out
├── evaluation/     # Environment-aware scorers
└── mcp_serve/      # MCP server exposing harness tools
```

## The governance layer

### Executable contracts
A contract answers six questions before any action runs: **why** (purpose), **where** (scope), **what may** (allowed effects/tools), **what must never** (forbidden effects), **how much** (budget, timeout), and **how we know** (success criteria). Contracts have a lifecycle (`DRAFTING → ACTIVE → PAUSED/COMPLETED/FAILED`), a content fingerprint, and fail-closed budget checks.

### Fail-closed policy
Ordered rules, first match wins, default `DENY`. Conditions are a whitelisted subset of Python expressions, interpreted over the AST without `eval`: no attribute access (except `.get()` on mappings), comprehensions or imports. Every decision is logged to the bus.

### Run-scoped budgets
A price book per model (USD per 1M tokens, conservative fallback flagged as approximate). Caps on cost, steps, and tokens. Exceeding a cap stops the run — never continue-with-debt.

### Hash-chained audit
Append-only JSONL with a SHA-256 hash chain (`prev_hash` per event), tamper detection on restore, and MAEB-style audit events (delegated identity, policy verdict, pre-action hash, mediation outcome, side-effect handle, trace linkage).

### Empirical gates
Paired bootstrap with 95% confidence intervals. Validation items decide; test items only report. A change ships only if it is statistically significant and cost-positive (value per cost).

### Non-blocking HITL
A signal inbox with exactly-once semantics (effect log prevents duplicates after a crash). Risk is classified by blast radius and reversibility — never by model confidence. Routing: `AUTO / ADVISORY / BLOCKING / ON_THE_LOOP`.

## Minimal example

```python
from warden.core.bus import EventBus
from warden.core.contracts import Contract
from warden.core.policy import PolicyEngine, PolicyRule, Action
from warden.governance.budget import BudgetGuard

bus = EventBus(run_id="demo", path="/tmp/demo.jsonl")

contract = Contract(
    purpose="Summarize a repo and open a draft PR",
    scope=["repo/"],
    allowed_effects=["read", "write", "execute"],
    forbidden_effects=["publish", "network"],
    budget_usd=2.0,
    budget_steps=50,
    timeout_seconds=600,
    tools=["read_file", "write_file"],
    success_criteria=["draft PR exists"],
)

policy = PolicyEngine(default_action=Action.DENY)
policy.add_rule(PolicyRule(condition="True", action=Action.ALLOW, name="demo"))

guard = BudgetGuard(max_usd=2.0, max_steps=50)

# Governed actions now flow through policy + budget + bus.
```

See `examples/` for complete walkthroughs.

## Why these choices

- **The log is the truth, not RAM.** Every component reconstructs state from the event bus; a crash loses at most one event.
- **Fail-closed everywhere.** Budget overflow, invalid transitions, malformed commands, and policy errors stop the run. Governance that can be bypassed is not governance.
- **Governance overhead is measured.** The reporter counts how many actions were gated, gate latency, and the cost of governing — so you can tune it, not guess it.
- **Sandbox + budget rarely coexist in the wild.** Most harnesses ship one or the other. This template ships both, plus audit and empirical gates.

## License

MIT — see [LICENSE](LICENSE).

## Related

Built and dogfooded with the [Melian](https://github.com/PDasilva22/melian) governance harness.