"""Tests for the event bus: append-only log, hash chain, pub/sub, restore."""

import pytest
from pathlib import Path

from warden.core.bus import Event, EventBus, hash_event


@pytest.fixture
def bus(tmp_path):
    return EventBus(run_id="run-test", path=tmp_path / "events.jsonl")


class TestPublishAndSubscribe:
    def test_publish_returns_event(self, bus):
        event = bus.publish(actor="agent", type="run.init", payload={"goal": "x"})
        assert isinstance(event, Event)
        assert event.run_id == "run-test"
        assert event.seq == 0
        assert event.type == "run.init"
        assert event.actor == "agent"
        assert event.payload == {"goal": "x"}

    def test_seq_increments(self, bus):
        e0 = bus.publish(actor="a", type="t", payload={})
        e1 = bus.publish(actor="a", type="t", payload={})
        e2 = bus.publish(actor="a", type="t", payload={})
        assert (e0.seq, e1.seq, e2.seq) == (0, 1, 2)

    def test_prev_hash_chaining(self, bus):
        e0 = bus.publish(actor="a", type="t", payload={})
        e1 = bus.publish(actor="a", type="t", payload={})
        assert e0.prev_hash == EventBus.GENESIS_HASH
        assert e1.prev_hash == e0.hash

    def test_subscriber_notified(self, bus):
        received = []
        bus.subscribe("llm.call", lambda e: received.append(e))
        bus.publish(actor="a", type="llm.call", payload={"tokens": 10})
        bus.publish(actor="a", type="other", payload={})
        assert len(received) == 1
        assert received[0].type == "llm.call"

    def test_wildcard_subscriber(self, bus):
        received = []
        bus.subscribe("*", lambda e: received.append(e.type))
        bus.publish(actor="a", type="x", payload={})
        bus.publish(actor="a", type="y", payload={})
        assert received == ["x", "y"]


class TestPersistence:
    def test_events_written_to_disk(self, bus):
        bus.publish(actor="a", type="t", payload={"k": "v"})
        assert bus.path.exists()
        lines = bus.path.read_text().strip().split("\n")
        assert len(lines) == 1
        data = __import__("json").loads(lines[0])
        assert data["type"] == "t"
        assert data["payload"] == {"k": "v"}

    def test_restore_rebuilds_state(self, tmp_path):
        path = tmp_path / "events.jsonl"
        bus1 = EventBus(run_id="r", path=path)
        bus1.publish(actor="a", type="t1", payload={"n": 1})
        bus1.publish(actor="a", type="t2", payload={"n": 2})

        bus2 = EventBus(run_id="r", path=path)
        events = bus2.restore()
        assert len(events) == 2
        assert events[0].type == "t1"
        assert events[1].type == "t2"
        # seq continues correctly after restore
        e = bus2.publish(actor="a", type="t3", payload={})
        assert e.seq == 2

    def test_restore_detects_tampering(self, tmp_path):
        path = tmp_path / "events.jsonl"
        bus1 = EventBus(run_id="r", path=path)
        bus1.publish(actor="a", type="t", payload={"good": True})
        bus1.publish(actor="a", type="t", payload={"good": True})

        # Tamper with the first event's payload
        lines = path.read_text().strip().split("\n")
        import json
        data = json.loads(lines[0])
        data["payload"] = {"good": False, "tampered": True}
        lines[0] = json.dumps(data, sort_keys=True)
        path.write_text("\n".join(lines) + "\n")

        bus2 = EventBus(run_id="r", path=path)
        assert bus2.verify_chain() is False


class TestHashChain:
    def test_hash_is_deterministic(self):
        e = Event(run_id="r", seq=0, actor="a", type="t", payload={"x": 1},
                  prev_hash=EventBus.GENESIS_HASH, timestamp=1000.0)
        e2 = Event(run_id="r", seq=0, actor="a", type="t", payload={"x": 1},
                   prev_hash=EventBus.GENESIS_HASH, timestamp=1000.0)
        assert e.hash == e2.hash == hash_event(e)

    def test_different_payload_different_hash(self):
        e1 = Event(run_id="r", seq=0, actor="a", type="t", payload={"x": 1},
                   prev_hash=EventBus.GENESIS_HASH, timestamp=1000.0)
        e2 = Event(run_id="r", seq=0, actor="a", type="t", payload={"x": 2},
                   prev_hash=EventBus.GENESIS_HASH, timestamp=1000.0)
        assert e1.hash != e2.hash

    def test_verify_chain_on_clean_log(self, bus):
        bus.publish(actor="a", type="t", payload={})
        bus.publish(actor="a", type="t", payload={})
        assert bus.verify_chain() is True

    def test_round_trip_json(self):
        e = Event(run_id="r", seq=5, actor="agent", type="llm.call",
                  payload={"model": "gpt-4", "tokens": 42},
                  prev_hash="abc", timestamp=123.456)
        e2 = Event.from_json(e.to_json())
        assert e2.run_id == e.run_id
        assert e2.seq == e.seq
        assert e2.payload == e.payload
        assert e2.hash == e.hash


class TestRotation:
    def test_rotation_creates_new_segment(self, tmp_path):
        path = tmp_path / "events.jsonl"
        bus = EventBus(run_id="r", path=path, max_bytes=200)
        # Publish enough events to exceed max_bytes
        for i in range(20):
            bus.publish(actor="a", type="t", payload={"i": i, "pad": "x" * 50})
        # Original path should have been rotated at some point
        segments = list(tmp_path.glob("events*.jsonl"))
        assert len(segments) >= 1

    def test_rotation_keeps_every_event_and_the_chain(self, tmp_path):
        """Rotations within one second must not overwrite earlier segments."""
        path = tmp_path / "events.jsonl"
        bus = EventBus(run_id="r", path=path, max_bytes=600)
        for i in range(20):
            bus.publish(actor="a", type="t", payload={"i": i})
        assert len(list(tmp_path.glob("events.*.jsonl"))) > 1

        reopened = EventBus(run_id="r", path=path, max_bytes=600)
        assert [e.payload["i"] for e in reopened.restore()] == list(range(20))
        reopened.publish(actor="a", type="t", payload={"i": 20})
        assert EventBus(run_id="r", path=path).verify_chain() is True

    def test_missing_rotated_segment_breaks_the_chain(self, tmp_path):
        path = tmp_path / "events.jsonl"
        bus = EventBus(run_id="r", path=path, max_bytes=600)
        for i in range(20):
            bus.publish(actor="a", type="t", payload={"i": i})
        sorted(tmp_path.glob("events.*.jsonl"))[0].unlink()
        assert EventBus(run_id="r", path=path).verify_chain() is False


class TestEdgeCases:
    def test_empty_restore(self, tmp_path):
        bus = EventBus(run_id="r", path=tmp_path / "nonexistent.jsonl")
        events = bus.restore()
        assert events == []

    def test_filter_by_type(self, bus):
        bus.publish(actor="a", type="x", payload={})
        bus.publish(actor="a", type="y", payload={})
        bus.publish(actor="a", type="x", payload={})
        assert len(bus.events("x")) == 2
        assert len(bus.events("y")) == 1
        assert len(bus.events()) == 3

    def test_last_hash_tracks_chain(self, bus):
        assert bus.last_hash == EventBus.GENESIS_HASH
        e = bus.publish(actor="a", type="t", payload={})
        assert bus.last_hash == e.hash