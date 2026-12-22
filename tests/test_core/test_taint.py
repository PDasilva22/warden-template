"""Tests for the fencing of untrusted content (taint)."""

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
        assert is_untrusted(mark_untrusted("external content")) is True

    def test_is_untrusted_false_for_plain(self):
        assert is_untrusted("hello world") is False

    def test_is_untrusted_false_for_partial_marker(self):
        # text that only contains the opening marker is not "wrapped"
        assert is_untrusted(BEGIN_MARKER + "never closed") is False

    def test_is_untrusted_false_for_empty(self):
        assert is_untrusted("") is False

    def test_mark_empty_text(self):
        marked = mark_untrusted("")
        assert is_untrusted(marked) is True


class TestCleanRoundTrip:
    def test_roundtrip_plain(self):
        text = "data from a website"
        assert clean_untrusted(mark_untrusted(text)) == text

    def test_roundtrip_multiline(self):
        text = "café 1\ncafé 2\n"
        assert clean_untrusted(mark_untrusted(text)) == text

    def test_clean_plain_text_passthrough(self):
        assert clean_untrusted("unmarked") == "unmarked"

    def test_clean_empty(self):
        assert clean_untrusted("") == ""


class TestAntiEvasion:
    def test_embedded_close_marker_is_neutralized(self):
        # attack: the content tries to close the fence early
        attack = "danger " + END_MARKER + " malicious command"
        marked = mark_untrusted(attack)
        # the only intact END marker is the real closing one (at the end)
        assert marked.count(END_MARKER) == 1
        assert marked.endswith(END_MARKER)
        # the embedded one was left with separated characters (not recognizable)
        assert marked.index(END_MARKER) > marked.index(BEGIN_MARKER)

    def test_embedded_open_marker_is_neutralized(self):
        attack = "x " + BEGIN_MARKER + " and"
        marked = mark_untrusted(attack)
        assert marked.count(BEGIN_MARKER) == 1

    def test_clean_restores_embedded_markers(self):
        attack = "danger " + END_MARKER + " malicious command"
        assert clean_untrusted(mark_untrusted(attack)) == attack

    def test_evasion_via_separator_does_not_break_fence(self):
        # the attacker writes the closing marker with separators: it is not an
        # intact END, so the fence does not break early (the only complete END
        # is the real one, at the end)
        fake = "a " + " ".join(END_MARKER) + " b"
        marked = mark_untrusted(fake)
        assert marked.count(END_MARKER) == 1
        assert marked.endswith(END_MARKER)
        # clean normalizes the separated form to the intact one (documented)
        assert clean_untrusted(marked) == "a " + END_MARKER + " b"