"""Tests for OpenAIProvider: lazy SDK import + injectable mock client (sin red)."""

import sys
import types

import pytest

from warden.providers.base import BaseProvider, ProviderResult
from warden.providers.openai import MockOpenAIClient, OpenAIProvider


# -- helpers ---------------------------------------------------------------


def _block_sdk_module(monkeypatch):
    """Simular que el SDK openai NO está instalado bloqueando el import."""
    monkeypatch.setitem(sys.modules, "openai", None)


class _FakeResponse:
    """Respuesta determinista que imita el shape del SDK openai >= 1.0."""

    def __init__(self, content="hello", prompt_tokens=7, completion_tokens=3):
        self.choices = [
            types.SimpleNamespace(message=types.SimpleNamespace(content=content))
        ]
        self.usage = types.SimpleNamespace(
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
        )


class TestLazyImport:
    def test_module_import_does_not_import_sdk(self):
        """Importar el módulo providers.openai NO debe cargar el SDK openai.

        El SDK solo se importa dentro de __init__ (lazy), nunca en la cabecera.
        """
        import inspect

        import warden.providers.openai as mod

        src = inspect.getsource(mod)
        header = src.split("class ")[0]
        assert "import openai" not in header, "El SDK debe importarse lazy, no en la cabecera"

    def test_init_without_sdk_raises_clear_import_error(self, monkeypatch):
        _block_sdk_module(monkeypatch)
        with pytest.raises(ImportError) as exc_info:
            OpenAIProvider(api_key="sk-fake")
        assert "openai" in str(exc_info.value).lower()

    def test_error_message_mentions_extra(self, monkeypatch):
        _block_sdk_module(monkeypatch)
        with pytest.raises(ImportError, match="providers"):
            OpenAIProvider(api_key="sk-fake")


class TestMockClient:
    def test_mock_client_returns_deterministic_response(self):
        client = MockOpenAIClient(responses=["alpha", "beta"])
        r1 = client.chat.completions.create(
            model="gpt-test", messages=[{"role": "user", "content": "hi"}]
        )
        r2 = client.chat.completions.create(
            model="gpt-test", messages=[{"role": "user", "content": "hi"}]
        )
        assert r1.choices[0].message.content == "alpha"
        assert r2.choices[0].message.content == "beta"
        assert r1.usage.prompt_tokens > 0

    def test_mock_client_cycles_responses(self):
        client = MockOpenAIClient(responses=["solo"])
        for _ in range(3):
            r = client.chat.completions.create(
                model="gpt-test", messages=[{"role": "user", "content": "x"}]
            )
            assert r.choices[0].message.content == "solo"


class TestOpenAIProvider:
    def test_is_base_provider(self):
        p = OpenAIProvider(client=MockOpenAIClient(responses=["hi"]))
        assert isinstance(p, BaseProvider)

    def test_name_property(self):
        p = OpenAIProvider(client=MockOpenAIClient(responses=["hi"]))
        assert p.name == "openai"

    def test_generate_with_mock_client(self):
        client = MockOpenAIClient(responses=["hola mundo"], prompt_tokens=11, completion_tokens=4)
        p = OpenAIProvider(client=client, model="gpt-test")
        result = p.generate([{"role": "user", "content": "di hola"}])
        assert isinstance(result, ProviderResult)
        assert result.content == "hola mundo"
        assert result.input_tokens == 11
        assert result.output_tokens == 4
        assert result.model == "gpt-test"

    def test_generate_passes_kwargs_to_sdk(self):
        client = MockOpenAIClient(responses=["ok"])
        p = OpenAIProvider(client=client, model="gpt-test")
        p.generate(
            [{"role": "user", "content": "x"}],
            temperature=0.2,
            max_tokens=128,
        )
        assert client.last_call["kwargs"]["temperature"] == 0.2
        assert client.last_call["kwargs"]["max_tokens"] == 128
        assert client.last_call["model"] == "gpt-test"

    def test_generate_uses_default_model(self):
        client = MockOpenAIClient(responses=["ok"])
        p = OpenAIProvider(client=client)
        result = p.generate([{"role": "user", "content": "x"}])
        assert result.model  # no vacío
        assert client.last_call["model"]

    def test_price_per_1m_structure(self):
        p = OpenAIProvider(client=MockOpenAIClient(responses=["x"]))
        prices = p.get_price_per_1m()
        assert "input" in prices
        assert "output" in prices
        assert prices["input"] > 0
        assert prices["output"] > 0

    def test_multiple_generates_use_sequential_responses(self):
        client = MockOpenAIClient(responses=["uno", "dos", "tres"])
        p = OpenAIProvider(client=client, model="gpt-test")
        assert p.generate([{"role": "user", "content": "a"}]).content == "uno"
        assert p.generate([{"role": "user", "content": "b"}]).content == "dos"
        assert p.generate([{"role": "user", "content": "c"}]).content == "tres"