"""OpenAI provider with lazy SDK import and an injectable client for tests.

The `openai` SDK is NOT imported at module level: only in the constructor,
and only if no client is injected (ADR-0002 pattern: zero-dependency core;
the SDK is an extra, `pip install -e '.[providers]'`).

Tests without network or API keys use `MockOpenAIClient`, which mimics the
shape of the SDK >= 1.0 (chat.completions.create -> choices[].message.content
+ usage.prompt_tokens/completion_tokens) and answers deterministically.
"""

from __future__ import annotations

import itertools
from typing import Any

from warden.providers.base import BaseProvider, ProviderResult

# Reference price per 1M tokens (USD). A real runner should read the
# contract's price book; this fallback is conservative.
_DEFAULT_PRICE_PER_1M = {"input": 2.50, "output": 10.00}
_DEFAULT_MODEL = "gpt-4o-mini"


class MockOpenAIClient:
    """Deterministic fake client with the same surface as the openai SDK.

    Each call to `chat.completions.create` consumes the next response in the
    list; when they run out, the list starts over. Token counts are
    deterministic estimates (len//4) unless they are fixed.
    """

    def __init__(
        self,
        responses: list[str],
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
    ) -> None:
        self.responses = list(responses) or [""]
        self._cycle = itertools.cycle(self.responses)
        self._fixed_prompt = prompt_tokens
        self._fixed_completion = completion_tokens
        self.last_call: dict[str, Any] = {}
        self.call_count = 0
        self.chat = types_simple_namespace(completions=types_simple_namespace(create=self.create))

    def create(self, *, model: str, messages: list[dict[str, str]], **kwargs: Any):
        """Mimic openai.chat.completions.create. Records the last call."""
        self.call_count += 1
        self.last_call = {"model": model, "messages": messages, "kwargs": kwargs}
        content = next(self._cycle)
        prompt_tokens = self._fixed_prompt if self._fixed_prompt is not None else \
            sum(len(m.get("content", "")) for m in messages) // 4 + 1
        completion_tokens = self._fixed_completion if self._fixed_completion is not None else \
            max(1, len(content) // 4)
        message = types_simple_namespace(content=content)
        choice = types_simple_namespace(message=message)
        usage = types_simple_namespace(
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
        )
        return types_simple_namespace(choices=[choice], usage=usage)


def types_simple_namespace(**kwargs: Any) -> Any:
    """Local helper to build SimpleNamespace-like objects."""
    import types

    return types.SimpleNamespace(**kwargs)


class OpenAIProvider(BaseProvider):
    """OpenAI provider: chat completions with token tracking.

    Args:
        client: SDK client (or MockOpenAIClient). If None, the real SDK is
            instantiated with a lazy import (clear ImportError if it is not
            installed).
        model: default model for generate().
        api_key: key for the real client (only if client is None).
        price_per_1m: price book override for this provider.
    """

    def __init__(
        self,
        client: Any | None = None,
        model: str = _DEFAULT_MODEL,
        api_key: str | None = None,
        price_per_1m: dict[str, float] | None = None,
    ) -> None:
        if client is None:
            client = self._build_sdk_client(api_key)
        self._client: Any = client
        self._model = model
        self._price_per_1m = dict(price_per_1m or _DEFAULT_PRICE_PER_1M)

    @staticmethod
    def _build_sdk_client(api_key: str | None) -> Any:
        """Lazy import of the openai SDK, with a clear error if missing."""
        try:
            import openai  # lazy: the SDK is only loaded here
        except ImportError as exc:
            raise ImportError(
                "The OpenAI provider requires the 'openai' SDK. "
                "Install the extra from your checkout: pip install -e '.[providers]'"
            ) from exc
        return openai.OpenAI(api_key=api_key)

    @property
    def name(self) -> str:
        return "openai"

    def generate(self, messages: list[dict[str, str]], **kwargs: Any) -> ProviderResult:
        """Call chat.completions.create and return a ProviderResult."""
        model = kwargs.pop("model", self._model)
        response = self._client.chat.completions.create(
            model=model, messages=messages, **kwargs
        )
        content = response.choices[0].message.content or ""
        usage = response.usage
        return ProviderResult(
            content=content,
            input_tokens=getattr(usage, "prompt_tokens", 0),
            output_tokens=getattr(usage, "completion_tokens", 0),
            model=model,
        )

    def get_price_per_1m(self) -> dict[str, float]:
        return dict(self._price_per_1m)