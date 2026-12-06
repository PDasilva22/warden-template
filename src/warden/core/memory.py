"""Bounded cross-run memory with full-text search.

Distilled from Hermes memory (SA-13): the event bus is run-scoped and
append-only ("the log is the truth"); memory is the complementary layer —
small curated facts that survive ACROSS runs, under a hard character budget.
When the budget is exceeded, consolidation evicts lowest-priority then oldest
entries first. Facts live here; procedures belong to the skills module.

Storage: SQLite (stdlib). Full-text search uses FTS5 when available and
degrades gracefully to LIKE otherwise. snapshot() returns frozen,
deterministic content for prompt injection.
"""
from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MemoryEntry:
    id: int
    content: str
    category: str
    priority: int
    created: float


class Memory:
    """Bounded, searchable, cross-run memory.

    Budget enforcement is explicit: call consolidate() after adds. Eviction
    order is lowest priority first, then oldest created first. snapshot()
    applies its own budget to the formatted injection text.

    Context manager support: `with Memory(path) as mem: ...` closes cleanly.
    """

    def __init__(self, path: Path | str, max_chars: int = 8000):
        self.path = Path(path)
        self.max_chars = max_chars
        self.conn = sqlite3.connect(str(self.path))
        self.conn.row_factory = sqlite3.Row
        self._fts = self._init_schema()

    def _init_schema(self) -> bool:
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS memory (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'general',
                priority INTEGER NOT NULL DEFAULT 0,
                created REAL NOT NULL
            )"""
        )
        # FTS5 when available; LIKE fallback otherwise.
        try:
            self.conn.execute(
                """CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts
                   USING fts5(content, content='memory', content_rowid='id')"""
            )
            self.conn.execute(
                """CREATE TRIGGER IF NOT EXISTS memory_ai AFTER INSERT ON memory BEGIN
                       INSERT INTO memory_fts(rowid, content) VALUES (new.id, new.content);
                   END"""
            )
            self.conn.execute(
                """CREATE TRIGGER IF NOT EXISTS memory_ad AFTER DELETE ON memory BEGIN
                       DELETE FROM memory_fts WHERE rowid = old.id;
                   END"""
            )
            self.conn.commit()
            return True
        except sqlite3.OperationalError:
            return False  # no FTS5: search degrades to LIKE

    def add(self, content: str, category: str = "general", priority: int = 0) -> int:
        """Store one fact. Returns the entry id. Empty content is rejected."""
        if not content or not content.strip():
            raise ValueError("memory content must not be empty")
        cur = self.conn.execute(
            "INSERT INTO memory (content, category, priority, created) VALUES (?, ?, ?, ?)",
            (content.strip(), category, priority, time.time()),
        )
        self.conn.commit()
        if cur.lastrowid is None:  # pragma: no cover — SQLite always sets it on INSERT
            raise RuntimeError("insert did not return a row id")
        return int(cur.lastrowid)

    def search(self, query: str, limit: int = 10) -> list[MemoryEntry]:
        """Full-text search (FTS5 ranked, LIKE fallback). Empty query -> newest."""
        query = (query or "").strip()
        if not query:
            rows = self.conn.execute(
                "SELECT * FROM memory ORDER BY created DESC LIMIT ?", (limit,)
            ).fetchall()
        elif self._fts:
            tokens = [t for t in query.replace('"', " ").split() if t]
            match = " ".join(f'"{t}"' for t in tokens) or f'"{query}"'
            try:
                rows = self.conn.execute(
                    """SELECT m.* FROM memory_fts f
                       JOIN memory m ON m.id = f.rowid
                       WHERE memory_fts MATCH ?
                       ORDER BY bm25(memory_fts) LIMIT ?""",
                    (match, limit),
                ).fetchall()
            except sqlite3.OperationalError:
                rows = self._like_search(query, limit)
        else:
            rows = self._like_search(query, limit)
        return [self._row_to_entry(r) for r in rows]

    def _like_search(self, query: str, limit: int) -> list:
        like = f"%{query}%"
        return self.conn.execute(
            "SELECT * FROM memory WHERE content LIKE ? ORDER BY created DESC LIMIT ?",
            (like, limit),
        ).fetchall()

    def remove(self, entry_id: int) -> bool:
        cur = self.conn.execute("DELETE FROM memory WHERE id = ?", (entry_id,))
        self.conn.commit()
        return cur.rowcount > 0

    def list(self, category: str | None = None, limit: int = 100) -> list[MemoryEntry]:
        """Entries ordered by priority (desc) then age (asc) — stable order."""
        if category is None:
            rows = self.conn.execute(
                "SELECT * FROM memory ORDER BY priority DESC, created ASC LIMIT ?",
                (limit,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM memory WHERE category = ? "
                "ORDER BY priority DESC, created ASC LIMIT ?",
                (category, limit),
            ).fetchall()
        return [self._row_to_entry(r) for r in rows]

    def total_chars(self) -> int:
        row = self.conn.execute(
            "SELECT COALESCE(SUM(LENGTH(content)), 0) AS n FROM memory"
        ).fetchone()
        return int(row["n"])

    def consolidate(self) -> int:
        """Evict lowest-priority/oldest entries until under budget.

        Returns the number of evicted entries. Fails visible: if a single
        entry already exceeds the whole budget it is still evicted (the loop
        terminates because each pass removes exactly one row).
        """
        evicted = 0
        while self.total_chars() > self.max_chars:
            row = self.conn.execute(
                "SELECT id FROM memory ORDER BY priority ASC, created ASC LIMIT 1"
            ).fetchone()
            if row is None:
                break
            self.remove(int(row["id"]))
            evicted += 1
        return evicted

    def snapshot(self) -> str:
        """Frozen, deterministic content for prompt injection (budget-capped).

        Format: one `[category] content` line per entry, priority order.
        Truncation keeps whole lines.
        """
        entries = self.list()  # priority desc, created asc
        lines = [f"[{e.category}] {e.content}" for e in entries]
        text = "\n".join(lines)
        if len(text) > self.max_chars:
            kept: list[str] = []
            size = 0
            for line in lines:
                if size + len(line) + 1 > self.max_chars:
                    break
                kept.append(line)
                size += len(line) + 1
            text = "\n".join(kept)
        return text

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "Memory":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @staticmethod
    def _row_to_entry(row: sqlite3.Row) -> MemoryEntry:
        return MemoryEntry(
            id=row["id"],
            content=row["content"],
            category=row["category"],
            priority=row["priority"],
            created=row["created"],
        )