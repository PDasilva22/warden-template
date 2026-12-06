"""Fencing de contenido no confiable (tainting).

El contenido que entra al run desde fuentes externas (web, salida de
herramientas, texto de usuario) puede intentar romper el contexto del
agente inyectando los propios marcadores de la cerca (fence). Este
módulo provee un envoltorio simple y a prueba de evasión básica:

- ``mark_untrusted`` envuelve el texto en marcadores BEGIN/END.
- Antes de envolver, cualquier ocurrencia de los marcadores *embebidos*
  en el contenido se neutraliza separando sus caracteres con espacios,
  de modo que el primer marcador END que encuentra un consumidor es el
  verdadero final del bloque (no uno inyectado por el atacante).
- ``clean_untrusted`` deshace el envoltorio y re-compone los marcadores
  neutralizados, devolviendo el texto original.

Patrones industriales destilados (código original, nunca copiado):
- Delimitadores estilo ``code-fence`` (GitHub, YAML): marcadores de
  apertura y cierre explícitos. La neutralización de marcadores embebidos
  mediante separación de caracteres es una idea propia inspirada en la
  defensa contra fence-bypass en markdown sanitizers.
- Fail-open en ``clean_untrusted`` (texto sin marcar se devuelve tal
  cual): la función es de saneamiento, no de autorización.
"""

from __future__ import annotations

import re
from typing import Final

# ── Marcadores públicos ──────────────────────────────────────────────────

BEGIN_MARKER: Final[str] = "<<UNTRUSTED>>"
END_MARKER: Final[str] = "<<UNTRUSTED_END>>"


# ── Helpers internos ─────────────────────────────────────────────────────

def _separate(marker: str) -> str:
    """Devuelve *marker* con un espacio entre cada carácter."""
    return " ".join(marker)


def _separated_pattern(marker: str) -> re.Pattern[str]:
    """Regex que coincide con la forma separada *y* la forma original."""
    # `\s*` entre caracteres coincide con separados (espacios) y
    # continuos (nada), permitiendo que ``clean`` restaure ambos.
    return re.compile(r"\s*".join(re.escape(ch) for ch in marker))


# ── API pública ──────────────────────────────────────────────────────────


def mark_untrusted(text: str) -> str:
    """Envuelve *text* en marcadores BEGIN / END.

    Antes de envolver, neutraliza cualquier ocurrencia de los marcadores
    embebidos en el contenido separando sus caracteres con espacios.
    De este modo, un consumidor que busque el primer END visible siempre
    encontrará el verdadero marcador de cierre.
    """
    if not isinstance(text, str):
        raise TypeError(f"mark_untrusted requiere str, obtuvo {type(text).__name__}")
    neutralized = text.replace(BEGIN_MARKER, _separate(BEGIN_MARKER))
    neutralized = neutralized.replace(END_MARKER, _separate(END_MARKER))
    return f"{BEGIN_MARKER}{neutralized}{END_MARKER}"


def is_untrusted(text: str) -> bool:
    """Devuelve ``True`` si *text* está envuelto por BEGIN … END.

    La verificación es estricta: debe comenzar con BEGIN y terminar con
    END. El cierre con espacios (neutralizado) NO se reconoce como válido,
    lo que impide que un atacante elimine la marca simplemente reescribiendo
    el cierre.
    """
    if not isinstance(text, str):
        return False
    return (
        text.startswith(BEGIN_MARKER)
        and text.endswith(END_MARKER)
        and len(text) >= len(BEGIN_MARKER) + len(END_MARKER)
    )


def clean_untrusted(text: str) -> str:
    """Elimina el marcado de no confianza y devuelve texto plano.

    Si *text* no está marcado, se devuelve *tal cual*.
    Los marcadores embebidos neutralizados se re-compone con la forma
    original (separación de caracteres inversa).

    Round-trip: ``clean_untrusted(mark_untrusted(text)) == text`` para todo
    *text*, salvo que el texto original contenga ya la forma *separada* de
    un marcador (caso raro): en ese caso ``clean`` lo normaliza a la forma
    íntegra del marcador. La cerca en sí nunca se rompe antes de tiempo:
    ``mark_untrusted`` garantiza que el único marcador END íntegro es el
    cierre real.
    """
    if not isinstance(text, str):
        raise TypeError(f"clean_untrusted requiere str, obtuvo {type(text).__name__}")
    if not is_untrusted(text):
        return text
    inner = text[len(BEGIN_MARKER) : len(text) - len(END_MARKER)]
    inner = _separated_pattern(END_MARKER).sub(END_MARKER, inner)
    inner = _separated_pattern(BEGIN_MARKER).sub(BEGIN_MARKER, inner)
    return inner