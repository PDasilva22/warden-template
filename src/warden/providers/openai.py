"""OpenAI provider con import lazy del SDK y cliente inyectable para tests.

El SDK `openai` NO se importa en la cabecera del módulo: solo dentro del
constructor, y únicamente si no se inyecta un cliente (patrón ADR-0002:
core 0-deps; el SDK es un extra `pip install -e '.[providers]'`).

Para tests sin red ni API keys se usa `MockOpenAIClient`, que imita el
shape del SDK >= 1.0 (chat.completions.create -> choices[].message.content
+ usage.prompt_tokens/completion_tokens) y responde de forma determinista.
"""

from __future__ import annotations

import itertools
from typing import Any

from warden.providers.base import BaseProvider, ProviderResult

# Precio de referencia por 1M de tokens (USD). El runner real debería
# leer el price book del contrato; este fallback es conservador.
_DEFAULT_PRICE_PER_1M = {"input": 2.50, "output": 10.00}
_DEFAULT_MODEL = "gpt-4o-mini"


class MockOpenAIClient:
    """Cliente falso determinista con la misma superficie que el SDK openai.

    Cada llamada a `chat.completions.create` consume la siguiente respuesta
    de la lista; si se agotan, la última se repite en bucle. Los token
    counts son estimados deterministas (len//4) salvo que se fijen.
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
        """Imita openai.chat.completions.create. Registra la última llamada."""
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
    """Helper local para construir objetos tipo SimpleNamespace sin import costoso."""
    import types

    return types.SimpleNamespace(**kwargs)


class OpenAIProvider(BaseProvider):
    """Provider de OpenAI: chat completions con tracking de tokens.

    Args:
        client: cliente del SDK (o MockOpenAIClient). Si es None, se
            instancia el SDK real con import lazy (ImportError claro si
            no está instalado).
        model: modelo por defecto para generate().
        api_key: key para el cliente real (solo si client is None).
        price_per_1m: override del price book para este provider.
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
        """Import lazy del SDK openai con error claro si no está instalado."""
        try:
            import openai  # lazy: solo aquí se carga el SDK
        except ImportError as exc:
            raise ImportError(
                "El provider OpenAI requiere el SDK 'openai'. "
                "Install the extra from your checkout: pip install -e '.[providers]'"
            ) from exc
        return openai.OpenAI(api_key=api_key)

    @property
    def name(self) -> str:
        return "openai"

    def generate(self, messages: list[dict[str, str]], **kwargs: Any) -> ProviderResult:
        """Llama a chat.completions.create y devuelve ProviderResult."""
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