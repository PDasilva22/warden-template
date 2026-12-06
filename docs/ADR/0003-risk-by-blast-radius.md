# ADR-0003: Risk by blast radius, never by model confidence

- **Status:** accepted
- **Date:** 2026-12-05
- **Deciders:** PDasilva22, Hermes agent

## Context

Harnesses that let the model self-assess risk ("this seems safe") are exploitable: a prompt-injected or hallucinating model can downgrade its own risk. Field evidence (Claude Code's deny-tracking, Windsurf's org policy, Codex's orthogonal approval×sandbox) shows governance must be **outside** the model's judgment.

## Decision

- **Risk classification is deterministic**: `RiskClassifier.classify(action_type, tool_name, target, parameters)` scores by **blast radius** (how many systems the action touches) and **reversibility** (can it be undone?). Model confidence is never an input.
- **Routing**: `AUTO` (low risk + reversible), `ADVISORY` (medium — notify, don't block), `BLOCKING` (high or irreversible — human approval with expiring token), `ON_THE_LOOP` (observe only).
- **HITL inbox is non-blocking**: signals persist to JSONL with exactly-once semantics via an effect log; in-doubt signals surface rather than silently retry.
- **Approval tokens expire**; a stale approval does not authorize a re-run.

## Consequences

- Positive: governance survives a compromised or confused model; auditors can replay why each action was gated.
- Negative: deterministic classification can be over-cautious on unusual actions (accepted — fail-closed is the default posture; users can tune rules, not bypass them).