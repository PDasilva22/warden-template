"""Tests for AnthropicProvider: lazy SDK import + injectable mock client (sin red)."""

import sys
import types

import pytest

from warden.providers.base import BaseProvider, ProviderResult
from warden.providers.anthropic import AnthropicProvider, MockAnthropicClient


def _block_sdk_module(monkeypatch):
    """Simular que el SDK anthropic NO está instalado bloqueando el import."""
    monkeypatch.setitem(sys.modules, "anthropic", None)


class TestLazyImport:
    def test_no_top_level_sdk_import(self):
        import inspect

        import warden.providers.anthropic as mod

        src = inspect.getsource(mod)
        header = src.split("class ")[0]
        assert "import anthropic" not in header, "El SDK debe importarse lazy"

    def test_init_without_sdk_raises_clear_import_error(self, monkeypatch):
        _block_sdk_module(monkeypatch)
        with pytest.raises(ImportError) as exc_info:
            AnthropicProvider(api_key="sk-ant-fake")
        assert "anthropic" in str(exc_info.value).lower()

    def test_error_message_mentions_extra(self, monkeypatch):
        _block_sdk_module(monkeypatch)
        with pytest.raises(ImportError, match="providers"):
            AnthropicProvider(api_key="sk-ant-fake")


class TestMockClient:
    def test_mock_returns_deterministic_response(self):
        client = MockAnthropicClient(responses=["hola", "adiós"])
        r1 = client.messages.create(
            model="claude-test", max_tokens=10, messages=[{"role": "user", "content": "x"}]
        )
        r2 = client.messages.create(
            model="claude-test", max_tokens=10, messages=[{"role": "user", "content": "x"}]
        )
        assert r1.content[0].text == "hola"
        assert r2.content[0].text == "adiós"

    def test_mock_usage_counts(self):
        client = MockAnthropicClient(responses=["x"], input_tokens=20, output_tokens=8)
        r = client.messages.create(
            model="claude-test", max_tokens=10, messages=[{"role": "user", "content": "x"}]
        )
        assert r.usage.input_tokens == 20
        assert r.usage.output_tokens == 8


class TestAnthropicProvider:
    def test_is_base_provider(self):
        p = AnthropicProvider(client=MockAnthropicClient(responses=["hi"]))
        assert isinstance(p, BaseProvider)

    def test_name_property(self):
        p = AnthropicProvider(client=MockAnthropicClient(responses=["hi"]))
        assert p.name == "anthropic"

    def test_generate_with_mock_client(self):
        client = MockAnthropicClient(responses=["respuesta", ], input_tokens=5, output_tokens=9)
        p = AnthropicProvider(client=client, model="claude-test")
        result = p.generate([{"role": "user", "content": "pregunta"}])
        assert isinstance(result, ProviderResult)
        assert result.content == "respuesta"
        assert result.input_tokens == 5
        assert result.output_tokens == 9
        assert result.model == "claude-test"

    def test_generate_concatenates_multi_block_content(self):
        client = MockAnthropicClient(responses=["parcial"])
        # Sobrescribir la respuesta para simular bloques múltiples
        original_create = client.messages.create

        def multi_block(**kwargs):
            resp = original_create(**kwargs)
            resp.content = [
                types.SimpleNamespace(text="parte1 "),
                types.SimpleNamespace(text="parte2"),
            ]
            return resp

        client.messages.create = multi_block  # type: ignore[method-assign]
        p = AnthropicProvider(client=client, model="claude-test")
        result = p.generate([{"role": "user", "content": "x"}])
        assert result.content == "parte1 parte2"

    def test_generate_passes_kwargs(self):
        client = MockAnthropicClient(responses=["ok"])
        p = AnthropicProvider(client=client, model="claude-test")
        p.generate(
            [{"role": "user", "content": "x"}],
            temperature=0.7,
            max_tokens=256,
        )
        # max_tokens es parámetro nombrado del SDK; temperature va en kwargs.
        assert client.last_call["max_tokens"] == 256
        assert client.last_call["kwargs"]["temperature"] == 0.7

    def test_price_per_1m_structure(self):
        p = AnthropicProvider(client=MockAnthropicClient(responses=["x"]))
        prices = p.get_price_per_1m()
        assert "input" in prices
        assert "output" in prices
        assert prices["input"] > 0
        assert prices["output"] > 0