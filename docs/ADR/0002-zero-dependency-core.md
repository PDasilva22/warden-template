# ADR-0002: Zero-dependency core, lazy provider SDKs

- **Status:** accepted
- **Date:** 2026-12-05
- **Deciders:** PDasilva22, Hermes agent

## Context

A template that others fork must install cleanly anywhere. Hard dependencies on model SDKs (openai, anthropic), OTel, or MCP break minimal environments and force version pins on consumers who don't use those features.

## Decision

- **Core (`core/`, `governance/`, `observability/` basics, `evaluation/`) is stdlib-only**, Python ≥ 3.10. Dataclasses, enums, hashlib, json, sqlite where needed.
- **Provider SDKs are extras with lazy imports**: `providers/openai.py` imports `openai` only at instantiation; missing SDK raises a clear `ImportError` naming the extra (`pip install warden[providers]`).
- **OTel follows the Protocol + NoOp pattern**: `observability/otel.py` defines a `TracingProvider` protocol; `NoOpProvider` is the default; `OTelProvider` degrades to NoOp with a warning if the SDK is absent — never crashes.
- **MCP server is an extra** (`warden[mcp]`), lazy import, clear degradation.

## Consequences

- Positive: `pip install warden` works anywhere; tests run with zero network and zero SDKs; consumers opt into exactly what they use.
- Negative: provider code paths are untestable in CI without mocks (accepted — tests use injectable mock clients).