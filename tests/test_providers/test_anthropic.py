"""Tests for AnthropicProvider: lazy SDK import + injectable mock client (no network)."""

import sys
import types

import pytest

from warden.providers.base import BaseProvider, ProviderResult
from warden.providers.anthropic import AnthropicProvider, MockAnthropicClient


def _block_sdk_module(monkeypatch):
    """Simulate that the anthropic SDK is NOT installed by blocking the import."""
    monkeypatch.setitem(sys.modules, "anthropic", None)


class TestLazyImport:
    def test_no_top_level_sdk_import(self):
        import inspect

        import warden.providers.anthropic as mod

        src = inspect.getsource(mod)
        header = src.split("class ")[0]
        assert "import anthropic" not in header, "The SDK must be imported lazily"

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
        client = MockAnthropicClient(responses=["hello", "goodbye"])
        r1 = client.messages.create(
            model="claude-test", max_tokens=10, messages=[{"role": "user", "content": "x"}]
        )
        r2 = client.messages.create(
            model="claude-test", max_tokens=10, messages=[{"role": "user", "content": "x"}]
        )
        assert r1.content[0].text == "hello"
        assert r2.content[0].text == "goodbye"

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
        client = MockAnthropicClient(responses=["response", ], input_tokens=5, output_tokens=9)
        p = AnthropicProvider(client=client, model="claude-test")
        result = p.generate([{"role": "user", "content": "question"}])
        assert isinstance(result, ProviderResult)
        assert result.content == "response"
        assert result.input_tokens == 5
        assert result.output_tokens == 9
        assert result.model == "claude-test"

    def test_generate_concatenates_multi_block_content(self):
        client = MockAnthropicClient(responses=["partial"])
        # Override the response to simulate multiple blocks
        original_create = client.messages.create

        def multi_block(**kwargs):
            resp = original_create(**kwargs)
            resp.content = [
                types.SimpleNamespace(text="part1 "),
                types.SimpleNamespace(text="part2"),
            ]
            return resp

        client.messages.create = multi_block  # type: ignore[method-assign]
        p = AnthropicProvider(client=client, model="claude-test")
        result = p.generate([{"role": "user", "content": "x"}])
        assert result.content == "part1 part2"

    def test_generate_passes_kwargs(self):
        client = MockAnthropicClient(responses=["ok"])
        p = AnthropicProvider(client=client, model="claude-test")
        p.generate(
            [{"role": "user", "content": "x"}],
            temperature=0.7,
            max_tokens=256,
        )
        # max_tokens is a named SDK parameter; temperature goes in kwargs.
        assert client.last_call["max_tokens"] == 256
        assert client.last_call["kwargs"]["temperature"] == 0.7

    def test_price_per_1m_structure(self):
        p = AnthropicProvider(client=MockAnthropicClient(responses=["x"]))
        prices = p.get_price_per_1m()
        assert "input" in prices
        assert "output" in prices
        assert prices["input"] > 0
        assert prices["output"] > 0