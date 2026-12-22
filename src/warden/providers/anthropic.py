"""Anthropic provider con import lazy del SDK y cliente inyectable para tests.

Mismo patrón que providers.openai (ADR-0002): el SDK `anthropic` solo se
importa dentro del constructor si no se inyecta cliente. `MockAnthropicClient`
imita el shape real (messages.create -> content[].text + usage) y responde
de forma determinista: tests sin red ni API keys.
"""

from __future__ import annotations

import itertools
import types
from typing import Any

from warden.providers.base import BaseProvider, ProviderResult

# Precio de referencia por 1M de tokens (USD). Conservador por defecto.
_DEFAULT_PRICE_PER_1M = {"input": 3.00, "output": 15.00}
_DEFAULT_MODEL = "claude-3-5-haiku-latest"


class MockAnthropicClient:
    """Cliente falso determinista con la superficie de anthropic.Anthropic.

    `messages.create` consume la siguiente respuesta de la lista (cíclica).
    Token counts fijos si se pasan; si no, estimación determinista.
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
        """Imita anthropic.messages.create. Registra la última llamada."""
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
    """Provider de Anthropic: messages API con tracking de tokens.

    Args:
        client: cliente del SDK (o MockAnthropicClient). Si es None, se
            instancia el SDK real con import lazy (ImportError claro si
            no está instalado).
        model: modelo por defecto para generate().
        api_key: key para el cliente real (solo si client is None).
        max_tokens: límite por defecto de tokens de salida.
        price_per_1m: override del price book para este provider.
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
        """Import lazy del SDK anthropic con error claro si no está instalado."""
        try:
            import anthropic  # lazy: solo aquí se carga el SDK
        except ImportError as exc:
            raise ImportError(
                "El provider Anthropic requiere el SDK 'anthropic'. "
                "Install the extra from your checkout: pip install -e '.[providers]'"
            ) from exc
        return anthropic.Anthropic(api_key=api_key)

    @property
    def name(self) -> str:
        return "anthropic"

    def generate(self, messages: list[dict[str, str]], **kwargs: Any) -> ProviderResult:
        """Llama a messages.create y devuelve ProviderResult.

        Anthropic espera max_tokens obligatorio; si no se pasa en kwargs,
        se usa el default del provider. El contenido (lista de bloques) se
        concatena en un único string.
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