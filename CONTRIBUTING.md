# Contributing

This is a template: most changes belong in your fork. Bug fixes, clearer docs and gaps in the governance layer are welcome here. For anything larger, open an issue first.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest tests/ -q
```

Install `.[all,dev]` to run the MCP test against the real SDK as well; it is skipped otherwise.

## Ground rules

- **No dependencies in the core.** SDKs are extras, imported only when used ([ADR-0002](docs/ADR/0002-zero-dependency-core.md)).
- **Fail closed.** When something is unknown, malformed or broken, the answer is no.
- **Policy conditions never reach `eval`.** Additions to the whitelist in `core/policy.py` need a test showing what they still reject.
- **Tests come with the change**, and they run without network or API keys.
- **Docs promise only what the code does.** The README code and the examples are executed by the tests.
