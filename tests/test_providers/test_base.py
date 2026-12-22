"""Tests for the provider base layer: ProviderResult contract, BaseProvider ABC."""

import pytest

from warden.providers.base import BaseProvider, ProviderResult


class TestProviderResult:
    def test_fields_and_defaults(self):
        r = ProviderResult(
            content="hello", input_tokens=10, output_tokens=5, model="m1"
        )
        assert r.content == "hello"
        assert r.input_tokens == 10
        assert r.output_tokens == 5
        assert r.model == "m1"

    def test_equality(self):
        a = ProviderResult(content="x", input_tokens=1, output_tokens=2, model="m")
        b = ProviderResult(content="x", input_tokens=1, output_tokens=2, model="m")
        assert a == b


class TestBaseProviderABC:
    def test_cannot_instantiate_abstract(self):
        with pytest.raises(TypeError):
            BaseProvider()  # type: ignore[abstract]

    def test_subclass_missing_methods_raises(self):
        class Incomplete(BaseProvider):
            @property
            def name(self) -> str:
                return "x"

        with pytest.raises(TypeError):
            Incomplete()  # type: ignore[abstract]

    def test_full_subclass_instantiates(self):
        class Dummy(BaseProvider):
            @property
            def name(self) -> str:
                return "dummy"

            def generate(self, messages, **kwargs):
                return ProviderResult(
                    content="ok", input_tokens=1, output_tokens=1, model="dummy-1"
                )

            def get_price_per_1m(self):
                return {"input": 1.0, "output": 2.0}

        p = Dummy()
        assert p.name == "dummy"
        result = p.generate([{"role": "user", "content": "hi"}])
        assert result.content == "ok"
        assert p.get_price_per_1m() == {"input": 1.0, "output": 2.0}

    def test_generate_receives_kwargs(self):
        seen = {}

        class KwargsSpy(BaseProvider):
            @property
            def name(self) -> str:
                return "spy"

            def generate(self, messages, **kwargs):
                seen.update(kwargs)
                seen["n_messages"] = len(messages)
                return ProviderResult(
                    content="", input_tokens=0, output_tokens=0, model="spy"
                )

            def get_price_per_1m(self):
                return {"input": 0.0, "output": 0.0}

        KwargsSpy().generate(
            [{"role": "user", "content": "a"}], temperature=0.5, max_tokens=64
        )
        assert seen == {"temperature": 0.5, "max_tokens": 64, "n_messages": 1}