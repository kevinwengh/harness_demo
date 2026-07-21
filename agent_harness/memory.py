from __future__ import annotations

import sqlite3
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Memory:
    kind: str
    content: str
    occurred_at: str | None = None


class MemoryStore:
    """Inspectable local memory using SQLite FTS5; no remote service is required."""

    def __init__(self, database: Path) -> None:
        """Open or create the local SQLite database and its FTS5 index."""
        database.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(database)
        self._connection.execute(
            "CREATE TABLE IF NOT EXISTS memory ("
            "id INTEGER PRIMARY KEY, kind TEXT NOT NULL, content TEXT NOT NULL, "
            "occurred_at TEXT)"
        )
        self._connection.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts "
            "USING fts5(content, kind UNINDEXED, occurred_at UNINDEXED, source_id UNINDEXED)"
        )
        self._connection.commit()

    def add(self, memory: Memory) -> None:
        """Persist one memory record and make its content searchable."""
        cursor = self._connection.execute(
            "INSERT INTO memory(kind, content, occurred_at) VALUES (?, ?, ?)",
            (memory.kind, memory.content, memory.occurred_at),
        )
        self._connection.execute(
            "INSERT INTO memory_fts(content, kind, occurred_at, source_id) VALUES (?, ?, ?, ?)",
            (memory.content, memory.kind, memory.occurred_at, cursor.lastrowid),
        )
        self._connection.commit()

    def search(self, query: str, limit: int = 5) -> list[Memory]:
        """Return up to ``limit`` FTS-ranked memories matching literal query terms."""
        if not query.strip():
            return []
        terms = " OR ".join(f'"{token}"' for token in re.findall(r"[A-Za-z0-9_]+", query))
        if not terms:
            return []
        rows = self._connection.execute(
            "SELECT kind, content, occurred_at FROM memory_fts "
            "WHERE memory_fts MATCH ? ORDER BY bm25(memory_fts) LIMIT ?",
            (terms, limit),
        ).fetchall()
        return [Memory(kind=row[0], content=row[1], occurred_at=row[2]) for row in rows]

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._connection.close()
