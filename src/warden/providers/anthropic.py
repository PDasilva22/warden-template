"""Anthropic provider with lazy SDK import and an injectable client for tests.

Same pattern as providers.openai (ADR-0002): the `anthropic` SDK is only
imported in the constructor, and only if no client is injected.
`MockAnthropicClient` mimics the real shape (messages.create ->
content[].text + usage) and answers deterministically: tests need no
network or API keys.
"""

from __future__ import annotations

import itertools
import types
from typing import Any

from warden.providers.base import BaseProvider, ProviderResult

# Reference price per 1M tokens (USD). Conservative by default.
_DEFAULT_PRICE_PER_1M = {"input": 3.00, "output": 15.00}
_DEFAULT_MODEL = "claude-3-5-haiku-latest"


class MockAnthropicClient:
    """Deterministic fake client with the surface of anthropic.Anthropic.

    `messages.create` consumes the next response in the list (cyclic).
    Token counts are fixed if given; otherwise, a deterministic estimate.
    """

    def __init__(
        self,
        responses: list[str],
        input_tokens: int | None = None,
        output_tokens: int | None = None,
    ) -> None:
        self.responses = list(responses) or [""]
        self._cycle = itertools.cycle(self.responses)
        self._fixed_input = input_tokens
        self._fixed_output = output_tokens
        self.last_call: dict[str, Any] = {}
        self.call_count = 0
        self.messages = types.SimpleNamespace(create=self.create)

    def create(self, *, model: str, max_tokens: int, messages: list[dict[str, str]], **kwargs: Any):
        """Mimic anthropic.messages.create. Records the last call."""
        self.call_count += 1
        self.last_call = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": messages,
            "kwargs": kwargs,
        }
        content_text = next(self._cycle)
        input_tokens = self._fixed_input if self._fixed_input is not None else \
            sum(len(m.get("content", "")) for m in messages) // 4 + 1
        output_tokens = self._fixed_output if self._fixed_output is not None else \
            max(1, len(content_text) // 4)
        block = types.SimpleNamespace(text=content_text)
        usage = types.SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens)
        return types.SimpleNamespace(content=[block], usage=usage)


class AnthropicProvider(BaseProvider):
    """Anthropic provider: messages API with token tracking.

    Args:
        client: SDK client (or MockAnthropicClient). If None, the real SDK
            is instantiated with a lazy import (clear ImportError if it is
            not installed).
        model: default model for generate().
        api_key: key for the real client (only if client is None).
        max_tokens: default output token limit.
        price_per_1m: price book override for this provider.
    """

    def __init__(
        self,
        client: Any | None = None,
        model: str = _DEFAULT_MODEL,
        api_key: str | None = None,
        max_tokens: int = 1024,
        price_per_1m: dict[str, float] | None = None,
    ) -> None:
        if client is None:
            client = self._build_sdk_client(api_key)
        self._client: Any = client
        self._model = model
        self._max_tokens = max_tokens
        self._price_per_1m = dict(price_per_1m or _DEFAULT_PRICE_PER_1M)

    @staticmethod
    def _build_sdk_client(api_key: str | None) -> Any:
        """Lazy import of the anthropic SDK, with a clear error if missing."""
        try:
            import anthropic  # lazy: the SDK is only loaded here
        except ImportError as exc:
            raise ImportError(
                "The Anthropic provider requires the 'anthropic' SDK. "
                "Install the extra from your checkout: pip install -e '.[providers]'"
            ) from exc
        return anthropic.Anthropic(api_key=api_key)

    @property
    def name(self) -> str:
        return "anthropic"

    def generate(self, messages: list[dict[str, str]], **kwargs: Any) -> ProviderResult:
        """Call messages.create and return a ProviderResult.

        Anthropic requires max_tokens; if it is not in kwargs, the provider's
        default is used. The content (a list of blocks) is concatenated into
        a single string.
        """
        model = kwargs.pop("model", self._model)
        max_tokens = kwargs.pop("max_tokens", self._max_tokens)
        response = self._client.messages.create(
            model=model, max_tokens=max_tokens, messages=messages, **kwargs
        )
        content = "".join(getattr(block, "text", "") for block in response.content)
        usage = response.usage
        return ProviderResult(
            content=content,
            input_tokens=getattr(usage, "input_tokens", 0),
            output_tokens=getattr(usage, "output_tokens", 0),
            model=model,
        )

    def get_price_per_1m(self) -> dict[str, float]:
        return dict(self._price_per_1m)