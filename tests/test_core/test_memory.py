"""Tests for warden.core.memory: add/search/remove/consolidate/snapshot."""
import pytest

from warden.core.memory import Memory


class TestAddSearch:
    def test_add_and_search(self, tmp_path):
        with Memory(tmp_path / "mem.db") as mem:
            mem.add("User prefers concise responses", category="user")
            mem.add("Deploy gate runs pytest before merge", category="process")
            results = mem.search("concise")
            assert len(results) == 1
            assert "concise" in results[0].content

    def test_search_no_results(self, tmp_path):
        with Memory(tmp_path / "mem.db") as mem:
            mem.add("hello world")
            assert mem.search("quantum") == []

    def test_empty_content_raises(self, tmp_path):
        with Memory(tmp_path / "mem.db") as mem:
            with pytest.raises(ValueError):
                mem.add("   ")

    def test_empty_query_returns_newest(self, tmp_path):
        with Memory(tmp_path / "mem.db") as mem:
            mem.add("first")
            mem.add("second")
            results = mem.search("")
            assert len(results) == 2
            assert results[0].content == "second"  # newest first


class TestRemoveList:
    def test_remove(self, tmp_path):
        with Memory(tmp_path / "mem.db") as mem:
            entry_id = mem.add("temporary fact")
            assert mem.remove(entry_id)
            assert mem.remove(entry_id) is False  # already gone
            assert mem.list() == []

    def test_list_orders_by_priority_then_age(self, tmp_path):
        with Memory(tmp_path / "mem.db") as mem:
            mem.add("low", priority=0)
            mem.add("high", priority=5)
            entries = mem.list()
            assert entries[0].content == "high"

    def test_list_by_category(self, tmp_path):
        with Memory(tmp_path / "mem.db") as mem:
            mem.add("a", category="x")
            mem.add("b", category="y")
            assert len(mem.list("x")) == 1
            assert mem.list("x")[0].content == "a"


class TestBudget:
    def test_total_chars(self, tmp_path):
        with Memory(tmp_path / "mem.db", max_chars=100) as mem:
            mem.add("abc")  # 3 chars
            assert mem.total_chars() == 3

    def test_consolidate_evicts_lowest_priority_oldest(self, tmp_path):
        with Memory(tmp_path / "mem.db", max_chars=20) as mem:
            mem.add("old low priority entry", priority=0)  # 23 chars
            mem.add("new high", priority=9)  # 8 chars
            evicted = mem.consolidate()
            assert evicted == 1
            contents = [e.content for e in mem.list()]
            assert "new high" in contents
            assert "old low priority entry" not in contents

    def test_consolidate_under_budget_is_noop(self, tmp_path):
        with Memory(tmp_path / "mem.db", max_chars=1000) as mem:
            mem.add("small")
            assert mem.consolidate() == 0

    def test_snapshot_respects_budget(self, tmp_path):
        with Memory(tmp_path / "mem.db", max_chars=60) as mem:
            mem.add("x" * 40, priority=1)
            mem.add("y" * 40, priority=0)
            snap = mem.snapshot()
            assert len(snap) <= 60
            assert snap  # not empty: first line fits


class TestSnapshot:
    def test_snapshot_deterministic(self, tmp_path):
        with Memory(tmp_path / "mem.db") as mem:
            mem.add("fact b", category="b")
            mem.add("fact a", category="a")
            s1 = mem.snapshot()
            s2 = mem.snapshot()
            assert s1 == s2
            assert "[b] fact b" in s1

    def test_snapshot_formats_category(self, tmp_path):
        with Memory(tmp_path / "mem.db") as mem:
            mem.add("a fact", category="proc")
            assert mem.snapshot() == "[proc] a fact"

    def test_persistence_across_instances(self, tmp_path):
        db = tmp_path / "mem.db"
        with Memory(db) as mem:
            mem.add("durable fact", category="user")
        with Memory(db) as mem:
            results = mem.search("durable")
            assert len(results) == 1
            assert results[0].content == "durable fact"