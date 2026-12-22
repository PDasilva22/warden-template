"""Fencing of untrusted content (tainting).

Content that enters the run from external sources (web, tool output, user
text) may try to break out of the agent's context by injecting the fence
markers themselves. This module provides a simple wrapper that resists
basic evasion:

- ``mark_untrusted`` wraps the text in BEGIN/END markers.
- Before wrapping, any occurrence of the markers *embedded* in the content
  is neutralized by separating its characters with spaces, so the first END
  marker a consumer finds is the real end of the block (not one injected by
  the attacker).
- ``clean_untrusted`` undoes the wrapping and puts the neutralized markers
  back together, returning the original text.

Distilled industry patterns (original code, never copied):
- ``code-fence`` style delimiters (GitHub, YAML): explicit opening and
  closing markers. Neutralizing embedded markers by separating characters is
  our own idea, inspired by the defence against fence bypass in markdown
  sanitizers.
- Fail-open in ``clean_untrusted`` (unmarked text is returned as is): the
  function sanitizes, it does not authorize.
"""

from __future__ import annotations

import re
from typing import Final

# ── Public markers ───────────────────────────────────────────────────────

BEGIN_MARKER: Final[str] = "<<UNTRUSTED>>"
END_MARKER: Final[str] = "<<UNTRUSTED_END>>"


# ── Internal helpers ─────────────────────────────────────────────────────

def _separate(marker: str) -> str:
    """Return *marker* with a space between every character."""
    return " ".join(marker)


def _separated_pattern(marker: str) -> re.Pattern[str]:
    """Regex matching both the separated form *and* the original form."""
    # `\s*` between characters matches separated (spaces) and
    # contiguous (nothing) forms, so that ``clean`` restores both.
    return re.compile(r"\s*".join(re.escape(ch) for ch in marker))


# ── Public API ───────────────────────────────────────────────────────────


def mark_untrusted(text: str) -> str:
    """Wrap *text* in BEGIN / END markers.

    Before wrapping, it neutralizes any occurrence of the markers embedded
    in the content by separating their characters with spaces. A consumer
    looking for the first visible END will therefore always find the real
    closing marker.
    """
    if not isinstance(text, str):
        raise TypeError(f"mark_untrusted requires str, got {type(text).__name__}")
    neutralized = text.replace(BEGIN_MARKER, _separate(BEGIN_MARKER))
    neutralized = neutralized.replace(END_MARKER, _separate(END_MARKER))
    return f"{BEGIN_MARKER}{neutralized}{END_MARKER}"


def is_untrusted(text: str) -> bool:
    """Return ``True`` if *text* is wrapped by BEGIN … END.

    The check is strict: it must start with BEGIN and end with END. A
    closing marker with spaces (neutralized) is NOT accepted as valid, which
    prevents an attacker from removing the mark just by rewriting the
    closing marker.
    """
    if not isinstance(text, str):
        return False
    return (
        text.startswith(BEGIN_MARKER)
        and text.endswith(END_MARKER)
        and len(text) >= len(BEGIN_MARKER) + len(END_MARKER)
    )


def clean_untrusted(text: str) -> str:
    """Remove the untrusted marking and return plain text.

    If *text* is not marked, it is returned *as is*.
    Neutralized embedded markers are put back into their original form
    (the reverse of the character separation).

    Round-trip: ``clean_untrusted(mark_untrusted(text)) == text`` for every
    *text*, unless the original already contains the *separated* form of a
    marker (rare): in that case ``clean`` normalizes it to the intact form of
    the marker. The fence itself never breaks early: ``mark_untrusted``
    guarantees that the only intact END marker is the real closing one.
    """
    if not isinstance(text, str):
        raise TypeError(f"clean_untrusted requires str, got {type(text).__name__}")
    if not is_untrusted(text):
        return text
    inner = text[len(BEGIN_MARKER) : len(text) - len(END_MARKER)]
    inner = _separated_pattern(END_MARKER).sub(END_MARKER, inner)
    inner = _separated_pattern(BEGIN_MARKER).sub(BEGIN_MARKER, inner)
    return inner