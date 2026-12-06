"""Tests for JIT secret management: in-memory store, injection, leak checks."""

import pytest

from warden.governance.secrets import (
    SecretLeakError,
    SecretNotFoundError,
    SecretStore,
    assert_clean,
)


class TestSecretStore:
    def test_set_and_get(self):
        store = SecretStore()
        store.set("api_key", "***")
        assert store.get("api_key") == "***"

    def test_get_unknown_raises(self):
        store = SecretStore()
        with pytest.raises(SecretNotFoundError):
            store.get("missing")

    def test_names_exposes_keys_not_values(self):
        store = SecretStore()
        store.set("api_key", "***")
        store.set("token", "***")
        assert store.names() == ["api_key", "token"]

    def test_never_persists_to_disk(self, tmp_path, monkeypatch):
        # El store vive solo en RAM: operar con él no crea ningún archivo.
        monkeypatch.chdir(tmp_path)
        store = SecretStore()
        store.set("api_key", "***")
        with store.inject_secret("api_key") as value:
            assert value == "***"
        store.get("api_key")
        assert list(tmp_path.iterdir()) == []

    def test_fresh_store_is_empty(self):
        # Sin persistencia, un store nuevo no conoce secretos anteriores.
        first = SecretStore()
        first.set("api_key", "***")
        second = SecretStore()
        assert second.names() == []
        with pytest.raises(SecretNotFoundError):
            second.get("api_key")

    def test_set_rejects_empty_name_or_value(self):
        store = SecretStore()
        with pytest.raises(ValueError):
            store.set("", "value")
        with pytest.raises(ValueError):
            store.set("key", "")


class TestInjectSecret:
    def test_context_manager_yields_value(self):
        store = SecretStore()
        store.set("api_key", "***")
        with store.inject_secret("api_key") as value:
            assert value == "***"

    def test_injection_tracked_while_active(self):
        store = SecretStore()
        store.set("api_key", "***")
        assert store.active_injections() == []
        with store.inject_secret("api_key"):
            assert store.active_injections() == ["api_key"]
        assert store.active_injections() == []

    def test_cleanup_after_exit_even_on_exception(self):
        store = SecretStore()
        store.set("api_key", "***")
        with pytest.raises(RuntimeError):
            with store.inject_secret("api_key"):
                raise RuntimeError("boom")
        assert store.active_injections() == []

    def test_inject_unknown_raises(self):
        store = SecretStore()
        with pytest.raises(SecretNotFoundError):
            with store.inject_secret("nope"):
                pass

    def test_usage_log_records_names_never_values(self):
        store = SecretStore()
        store.set("api_key", "***")
        with store.inject_secret("api_key"):
            pass
        usage = store.usage_log()
        assert len(usage) == 1
        assert usage[0]["name"] == "api_key"
        assert "***" not in str(usage)


class TestZeroSecretsInContext:
    def test_detects_secret_in_text(self):
        store = SecretStore()
        store.set("api_key", "sk-secret-value")
        leaked = store.leaked_names("log: using sk-secret-value for call")
        assert leaked == ["api_key"]

    def test_clean_text_passes(self):
        store = SecretStore()
        store.set("api_key", "***")
        assert store.leaked_names("log: calling API with injected credential") == []

    def test_assert_clean_raises_on_leak(self):
        store = SecretStore()
        store.set("token", "xoxb-secret")
        with pytest.raises(SecretLeakError) as excinfo:
            assert_clean("context contains xoxb-secret here", store)
        assert "token" in str(excinfo.value)

    def test_assert_clean_passes_when_clean(self):
        store = SecretStore()
        store.set("token", "***")
        assert_clean("clean context", store)  # no raises

    def test_redact_replaces_secret_values(self):
        store = SecretStore()
        store.set("api_key", "***")
        store.set("token", "***")
        redacted = store.redact("key=*** tok=xoxb-123-456")
        assert "***" not in redacted
        assert "***" not in redacted
        assert "REDACTED" in redacted

    def test_leak_scan_walks_nested_context(self):
        store = SecretStore()
        store.set("api_key", "***")
        context = {"messages": [{"role": "user", "content": "hi"}],
                   "meta": {"debug": "***"}}
        # verify_context recorre dicts, listas y strings anidados.
        assert store.verify_context(context) == ["api_key"]

    def test_verify_context_clean(self):
        store = SecretStore()
        store.set("api_key", "***")
        assert store.verify_context({"safe": ["nothing", "here"]}) == []
