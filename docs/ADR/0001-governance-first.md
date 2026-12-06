# ADR-0001: Governance-first, contract-first architecture

- **Status:** accepted
- **Date:** 2026-12-05
- **Deciders:** PDasilva22, Hermes agent

## Context

Agent harnesses in the field (Claude Code, Codex CLI, Cursor, Windsurf, Gemini CLI, Aider, Cline, Amp, OpenCode, Goose) converge on the same loop — model, tools, context — but differ sharply on governance. Production harnesses rarely ship sandbox + budget + audit together; autonomous harnesses ship budget but not verifiable audit. The research corpus (12 subagents, 300+ sources) shows a persistent gap: **external verifiability**.

## Decision

Build a template where **governance is the product and the agent loop is the adapter**:

1. **Event bus first.** Append-only JSONL with a SHA-256 hash chain is the substrate every other component consumes. "The log is the truth, not RAM."
2. **Contracts before execution.** Six mandatory questions (purpose, scope, allowed/forbidden effects, budget, success criteria) must be answered before any action runs. Lifecycle + fingerprint + amendments.
3. **Fail-closed everywhere.** Budget overflow stops the run (never continue-with-debt). Policy errors deny. Invalid transitions raise. Malformed commands fail.
4. **Governance overhead is measured.** The reporter quantifies what governing costs (gated actions %, latency, policy checks) so teams can tune rather than guess.

## Consequences

- Positive: forkable governance that production harnesses don't ship; audit trail suitable for compliance; empirical gates prevent silent regressions.
- Negative: more moving parts than a minimal harness; the minimum viable harness (~90 lines) is simpler.
- Neutral: template consumers can strip layers they don't need, but defaults are governance-on.