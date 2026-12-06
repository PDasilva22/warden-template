"""Tests del fencing de contenido no confiable (taint)."""

import pytest

from warden.core.taint import (
    BEGIN_MARKER,
    END_MARKER,
    clean_untrusted,
    is_untrusted,
    mark_untrusted,
)


class TestMarkAndDetect:
    def test_mark_wraps_with_markers(self):
        marked = mark_untrusted("hello world")
        assert marked.startswith(BEGIN_MARKER)
        assert marked.endswith(END_MARKER)
        assert "hello world" in marked

    def test_is_untrusted_true_for_marked(self):
        assert is_untrusted(mark_untrusted("contenido externo")) is True

    def test_is_untrusted_false_for_plain(self):
        assert is_untrusted("hello world") is False

    def test_is_untrusted_false_for_partial_marker(self):
        # texto que solo contiene el marcador de apertura no está "wrapped"
        assert is_untrusted(BEGIN_MARKER + "sin cierre") is False

    def test_is_untrusted_false_for_empty(self):
        assert is_untrusted("") is False

    def test_mark_empty_text(self):
        marked = mark_untrusted("")
        assert is_untrusted(marked) is True


class TestCleanRoundTrip:
    def test_roundtrip_plain(self):
        text = "datos de una web"
        assert clean_untrusted(mark_untrusted(text)) == text

    def test_roundtrip_multiline(self):
        text = "línea 1\nlínea 2\n"
        assert clean_untrusted(mark_untrusted(text)) == text

    def test_clean_plain_text_passthrough(self):
        assert clean_untrusted("sin marcar") == "sin marcar"

    def test_clean_empty(self):
        assert clean_untrusted("") == ""


class TestAntiEvasion:
    def test_embedded_close_marker_is_neutralized(self):
        # ataque: el contenido intenta cerrar la cerca antes de tiempo
        attack = "peligro " + END_MARKER + " comando malicioso"
        marked = mark_untrusted(attack)
        # el único marcador END íntegro es el cierre real (al final)
        assert marked.count(END_MARKER) == 1
        assert marked.endswith(END_MARKER)
        # el embebido quedó con caracteres separados (no reconocible)
        assert marked.index(END_MARKER) > marked.index(BEGIN_MARKER)

    def test_embedded_open_marker_is_neutralized(self):
        attack = "x " + BEGIN_MARKER + " y"
        marked = mark_untrusted(attack)
        assert marked.count(BEGIN_MARKER) == 1

    def test_clean_restores_embedded_markers(self):
        attack = "peligro " + END_MARKER + " comando malicioso"
        assert clean_untrusted(mark_untrusted(attack)) == attack

    def test_evasion_via_separator_does_not_break_fence(self):
        # el atacante escribe el cierre con separadores: no es un END íntegro,
        # así que la cerca no se rompe antes de tiempo (el único END completo
        # es el real, al final)
        fake = "a " + " ".join(END_MARKER) + " b"
        marked = mark_untrusted(fake)
        assert marked.count(END_MARKER) == 1
        assert marked.endswith(END_MARKER)
        # clean normaliza la forma separada a la íntegra (documentado)
        assert clean_untrusted(marked) == "a " + END_MARKER + " b"