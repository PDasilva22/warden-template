# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/). Until 1.0, minor versions may change the API.

## [0.1.0] - 2026-12-23

First release.

### Added

- `GovernedRunner`: every action goes through policy, budget and contract before it executes, and stops the run when one of them says no.
- Executable contracts with a lifecycle, a fingerprint and versioned amendments.
- Policy engine with ordered rules and default `DENY`. Conditions are interpreted over a whitelisted AST, without `eval`.
- Budget guard with caps on cost, steps and tokens.
- Event bus and audit trail: append-only JSONL with a SHA-256 hash chain.
- Building blocks: empirical gates, human-in-the-loop router and signal inbox, sandbox policy, secrets, checkpoints, scheduler, orchestrator, night sprint, scorers, tracer, reporter, skills and bounded memory.
- Optional extras: OpenAI and Anthropic adapters, OpenTelemetry, and an MCP server over stdio.
- Runnable examples in `examples/`, covered by the test suite together with the README code.

### Fixed before release

- The MCP server failed to start with the real MCP SDK 2.x. It is now tested against it.
- Event bus rotation (`max_bytes`) lost events when it rotated twice within a second, and a rotated log no longer verified.
- The reporter's approval latency was always empty, because the router did not record when approvals were requested and resolved.

### Removed before release

- The `sandbox` extra. It installed `docker`, which nothing used.

### Known limitations

- A hash chain does not reveal a changed or truncated tail unless you keep the last hash elsewhere.
- The sandbox module is a policy layer, not isolation.
- The runner does not enforce a contract's `scope`, `timeout_seconds`, `success_criteria` or `approval_required`.

[0.1.0]: https://github.com/PDasilva22/warden-template/releases/tag/v0.1.0
