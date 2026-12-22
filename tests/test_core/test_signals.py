"""Tests for the non-blocking HOTL inbox (signals + exactly-once)."""

import pytest

from warden.core.signals import (
    EffectLog,
    InvalidTransitionError,
    Signal,
    SignalError,
    SignalInbox,
    SignalState,
)


@pytest.fixture
def inbox(tmp_path):
    return SignalInbox(path=tmp_path / "signals.jsonl")


class TestPost:
    def test_post_returns_signal_pendiente(self, inbox):
        sig = inbox.post(sender="user", payload={"action": "deploy"})
        assert isinstance(sig, Signal)
        assert sig.state == SignalState.PENDIENTE
        assert sig.sender == "user"
        assert sig.payload == {"action": "deploy"}
        assert sig.id
        assert sig.timestamp > 0

    def test_post_persists_to_disk(self, tmp_path):
        path = tmp_path / "signals.jsonl"
        inbox = SignalInbox(path=path)
        sig = inbox.post(sender="u", payload={"k": "v"})
        assert path.exists()
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        assert sig.id in lines[0]

    def test_post_default_payload(self, inbox):
        sig = inbox.post(sender="u")
        assert sig.payload == {}


class TestDrain:
    def test_drain_returns_pending_and_marks_en_proceso(self, inbox):
        s1 = inbox.post(sender="a")
        s2 = inbox.post(sender="b")
        batch = inbox.drain()
        assert [s.id for s in batch] == [s1.id, s2.id]
        assert all(s.state == SignalState.EN_PROCESO for s in batch)

    def test_drain_is_non_blocking_when_empty(self, inbox):
        assert inbox.drain() == []

    def test_drain_twice_returns_empty(self, inbox):
        inbox.post(sender="a")
        inbox.drain()
        assert inbox.drain() == []

    def test_drain_only_takes_pending(self, inbox):
        inbox.post(sender="a")
        inbox.drain()
        s2 = inbox.post(sender="b")
        batch = inbox.drain()
        assert [s.id for s in batch] == [s2.id]


class TestConfirm:
    def test_confirm_marks_aplicado(self, inbox):
        sig = inbox.post(sender="u")
        inbox.drain()
        out = inbox.confirm(sig.id)
        assert out.state == SignalState.APLICADO
        assert inbox.get(sig.id).state == SignalState.APLICADO

    def test_confirm_records_effect(self, inbox):
        sig = inbox.post(sender="u")
        inbox.drain()
        inbox.confirm(sig.id)
        assert inbox.effects.has(sig.id) is True

    def test_confirm_is_idempotent(self, inbox):
        sig = inbox.post(sender="u")
        inbox.drain()
        inbox.confirm(sig.id)
        inbox.confirm(sig.id)  # second time: the effect is not duplicated
        assert inbox.effects.keys() == {sig.id}
        assert inbox.get(sig.id).state == SignalState.APLICADO

    def test_confirm_without_drain_fails(self, inbox):
        sig = inbox.post(sender="u")
        with pytest.raises(InvalidTransitionError):
            inbox.confirm(sig.id)

    def test_confirm_unknown_id_fails(self, inbox):
        with pytest.raises(SignalError):
            inbox.confirm("no-existe")


class TestPersistence:
    def test_state_survives_reopen(self, tmp_path):
        path = tmp_path / "signals.jsonl"
        inbox = SignalInbox(path=path)
        sig = inbox.post(sender="u", payload={"x": 1})
        inbox.drain()
        # "crash": new instance over the same log
        inbox2 = SignalInbox(path=path)
        restored = inbox2.get(sig.id)
        assert restored is not None
        assert restored.state == SignalState.EN_PROCESO
        assert restored.payload == {"x": 1}

    def test_all_and_pending(self, inbox):
        inbox.post(sender="a")
        s2 = inbox.post(sender="b")
        inbox.drain()
        assert len(inbox.all()) == 2
        assert [s.id for s in inbox.pending()] == []
        s3 = inbox.post(sender="c")
        assert [s.id for s in inbox.pending()] == [s3.id]


class TestEffectLog:
    def test_record_first_time_true_duplicate_false(self, tmp_path):
        log = EffectLog(tmp_path / "effects.jsonl")
        assert log.record("k1") is True
        assert log.record("k1") is False
        assert log.has("k1") is True
        assert log.has("k2") is False

    def test_log_persists_across_instances(self, tmp_path):
        path = tmp_path / "effects.jsonl"
        log = EffectLog(path)
        log.record("k1")
        log2 = EffectLog(path)
        assert log2.has("k1") is True
        assert log2.keys() == {"k1"}


class TestCrashRecovery:
    def test_effect_recorded_before_crash_recovers_aplicado(self, tmp_path):
        path = tmp_path / "signals.jsonl"
        inbox = SignalInbox(path=path)
        sig = inbox.post(sender="u")
        inbox.drain()
        # the effect ran and was recorded, but we crashed before confirm
        inbox.effects.record(sig.id)
        del inbox
        # after the crash: recover() reconciles without re-running
        inbox2 = SignalInbox(path=path)
        moved = inbox2.recover()
        assert [s.id for s in moved] == [sig.id]
        assert inbox2.get(sig.id).state == SignalState.APLICADO
        assert inbox2.in_doubt() == []

    def test_effect_missing_becomes_in_doubt(self, tmp_path):
        path = tmp_path / "signals.jsonl"
        inbox = SignalInbox(path=path)
        sig = inbox.post(sender="u")
        inbox.drain()
        # we crashed without recording the effect: unknown state
        del inbox
        inbox2 = SignalInbox(path=path)
        inbox2.recover()
        assert inbox2.get(sig.id).state == SignalState.IN_DOUBT
        assert [s.id for s in inbox2.in_doubt()] == [sig.id]

    def test_in_doubt_can_be_confirmed_after_review(self, tmp_path):
        path = tmp_path / "signals.jsonl"
        inbox = SignalInbox(path=path)
        sig = inbox.post(sender="u")
        inbox.drain()
        del inbox
        inbox2 = SignalInbox(path=path)
        inbox2.recover()
        # human review decides to apply it
        inbox2.confirm(sig.id)
        assert inbox2.get(sig.id).state == SignalState.APLICADO

    def test_recover_leaves_pending_alone(self, tmp_path):
        path = tmp_path / "signals.jsonl"
        inbox = SignalInbox(path=path)
        sig = inbox.post(sender="u")  # never drained
        del inbox
        inbox2 = SignalInbox(path=path)
        moved = inbox2.recover()
        assert moved == []
        assert inbox2.get(sig.id).state == SignalState.PENDIENTE