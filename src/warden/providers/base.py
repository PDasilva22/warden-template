"""Base provider: abstract layer for LLM inference, zero-dep from core.

Every provider exposes a generate() call that returns structured result
(content, token counts, model name) and a price book so the budget guard
can compute cost from real usage.

Design: the abstract base class carries the contract; concrete providers
(lazy-imported SDKs) implement generate() and get_price_per_1m().
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class ProviderResult:
    """Result returned by a provider's generate() call.

    Attributes are the minimum evidence required by the budget guard
    to compute per-run cost: model (for price lookup), input/output tokens.
    """

    content: str
    input_tokens: int
    output_tokens: int
    model: str


class BaseProvider(ABC):
    """Abstract base class for LLM providers.

    Subclasses must implement `name`, `generate()`, and `get_price_per_1m()`.
    The base class does not import any provider SDK — that happens lazily
    in the subclass constructor.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the provider's human-readable name (e.g. 'openai' or 'anthropic')."""

    @abstractmethod
    def generate(self, messages: list[dict[str, str]], **kwargs: Any) -> ProviderResult:
        """Send messages to the model and return the result.

        Args:
            messages: list of {role, content} dicts (OpenAI / Anthropic compatible).
            **kwargs: model-specific options (temperature, max_tokens, etc.).

        Returns:
            ProviderResult with content, token counts, and model name.
        """

    @abstractmethod
    def get_price_per_1m(self) -> dict[str, float]:
        """Return USD cost per 1 million tokens.

        Returns:
            Dict with 'input' and 'output' keys (e.g. {'input': 2.50, 'output': 10.0}).
        """