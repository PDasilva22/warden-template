"""JIT secret management: in-memory store, inject-at-use, zero-leak checks.

Design principles (the ones that survive audits):

1. The store NEVER persists. Secrets live in RAM for the lifetime of the
   process, full stop. There is no "cache to disk for convenience": a
   secret on disk is a secret leaked, just delayed. If durability is
   needed, use the platform's secret manager and fetch at boot.

2. Secrets are injected at the moment of use. `inject_secret(name)` is a
   context manager: the value exists only inside the `with` block, and
   the injection is cleaned up on exit — even on exception. No module
   holds a long-lived reference it forgot about.

3. Zero secrets in context. Contexts (prompts, logs, event payloads) are
   scanned before they leave the process: `leaked_names` / `verify_context`
   detect any stored secret value that appears in a string, and `redact`
   scrubs them. A governance harness that leaks the API key in an error
   message has failed governance, regardless of everything else.

4. Usage is logged, values never are. The usage log records WHICH secret
   was injected and WHEN — never the value itself.

Pure stdlib. Fail-closed: unknown names raise; empty names/values raise.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any, Iterator


class SecretNotFoundError(Exception):
    """Raised when a secret name is not in the store. Fail-closed."""


class SecretLeakError(Exception):
    """Raised when a secret value appears in a context that should be clean."""


class SecretStore:
    """In-memory secret store with JIT injection and leak detection.

    Usage::

        store = SecretStore()
        store.set("api_key", "***")
        with store.inject_secret("api_key") as key:
            client = build_client(api_key=key)   # used NOW, gone after
        assert store.verify_context(log_context) == []  # zero leaks
    """

    def __init__(self) -> None:
        # RAM only. No path, no file, no persistence — by construction.
        self._secrets: dict[str, str] = {}
        self._active: list[str] = []
        self._usage: list[dict] = []

    # -- store operations ------------------------------------------------

    def set(self, name: str, value: str) -> None:
        """Store a secret. Empty names or values are rejected."""
        if not name:
            raise ValueError("Secret name must be non-empty")
        if not value:
            raise ValueError("Secret value must be non-empty")
        self._secrets[name] = value

    def get(self, name: str) -> str:
        """Fetch a secret directly. Prefer inject_secret for JIT use.

        Raises SecretNotFoundError for unknown names (fail-closed).
        """
        if name not in self._secrets:
            raise SecretNotFoundError(f"Secret not found: {name!r}")
        return self._secrets[name]

    def names(self) -> list[str]:
        """Secret NAMES only, sorted. Values are never exposed here."""
        return sorted(self._secrets.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._secrets

    def __len__(self) -> int:
        return len(self._secrets)

    # -- JIT injection ---------------------------------------------------

    @contextmanager
    def inject_secret(self, name: str) -> Iterator[str]:
        """Yield the secret value ONLY inside the with-block.

        The injection is tracked while active and cleaned up on exit,
        even if the block raises. The usage log records the name and
        timestamp — never the value.
        """
        value = self.get(name)  # fail-closed before anything is yielded
        self._active.append(name)
        self._usage.append({"name": name, "timestamp": time.time()})
        try:
            yield value
        finally:
            # Cleanup even on exception: the active list must not lie.
            self._active.remove(name)

    def active_injections(self) -> list[str]:
        """Names of secrets currently injected (for runtime assertions)."""
        return list(self._active)

    def usage_log(self) -> list[dict]:
        """Injection history: names and timestamps, never values."""
        return [dict(entry) for entry in self._usage]

    # -- zero-secrets-in-context ------------------------------------------

    def leaked_names(self, text: str) -> list[str]:
        """Names of stored secrets whose VALUE appears in `text`."""
        leaked = []
        for name, value in self._secrets.items():
            if value and value in text:
                leaked.append(name)
        return sorted(leaked)

    def verify_context(self, context: Any) -> list[str]:
        """Recursively scan a context (dict/list/tuple/str) for leaks.

        Returns the sorted list of leaked secret NAMES. An empty list
        means the context is clean and safe to log or send.
        """
        found: set[str] = set()
        self._scan(context, found)
        return sorted(found)

    def _scan(self, obj: Any, found: set[str]) -> None:
        if isinstance(obj, str):
            found.update(self.leaked_names(obj))
        elif isinstance(obj, dict):
            for key, value in obj.items():
                if isinstance(key, str):
                    found.update(self.leaked_names(key))
                self._scan(value, found)
        elif isinstance(obj, (list, tuple, set, frozenset)):
            for item in obj:
                self._scan(item, found)

    def redact(self, text: str, placeholder: str = "REDACTED") -> str:
        """Replace every stored secret value in `text` with a placeholder."""
        redacted = text
        # Longest first so overlapping values don't leave fragments.
        for value in sorted(self._secrets.values(), key=len, reverse=True):
            redacted = redacted.replace(value, placeholder)
        return redacted


def assert_clean(text: str, store: SecretStore) -> None:
    """Raise SecretLeakError if any stored secret appears in `text`.

    Call this at every boundary where a context leaves the process
    (logging, event publishing, LLM prompts, error reports).
    """
    leaked = store.leaked_names(text)
    if leaked:
        raise SecretLeakError(
            f"Secret(s) {leaked} detected in context; refusing to emit"
        )
