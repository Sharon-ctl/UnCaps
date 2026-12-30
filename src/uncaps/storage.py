"""Persistent SQLite storage for UnCaps's important memories and evolving patterns."""

from __future__ import annotations

import json
import sqlite3
import time
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .patterns import extract_keywords, looks_sensitive

_MAX_TOP_KEYWORDS = 25


@dataclass(frozen=True, slots=True)
class MemoryRecord:
    """A single persisted memory entry."""

    id: int
    guild_id: int
    user_id: int | None
    kind: str
    content: str
    importance: int
    keywords: tuple[str, ...]
    hit_count: int
    created_at: float
    last_used_at: float


@dataclass(frozen=True, slots=True)
class UserStats:
    """Evolving interaction profile for a user inside a guild/DM scope."""

    guild_id: int
    user_id: int
    display_name: str
    interaction_count: int
    joke_count: int
    serious_count: int
    question_count: int
    last_seen_at: float

    @property
    def vibe_label(self) -> str:
        total = max(1, self.interaction_count)
        if self.joke_count / total >= 0.4 and self.joke_count >= 2:
            return "joker / banter-heavy"
        if self.serious_count / total >= 0.35 and self.serious_count >= 2:
            return "thoughtful / earnest"
        if self.question_count / total >= 0.5 and self.question_count >= 2:
            return "curious / question-asker"
        return "balanced / casual"


@dataclass(frozen=True, slots=True)
class GuildStats:
    """Evolving aggregate profile for a guild (or DM scope 0)."""

    guild_id: int
    total_interactions: int
    total_jokes: int
    top_keywords: tuple[tuple[str, int], ...]
    memory_count: int


def _normalize(text: str) -> str:
    return " ".join(text.lower().split()).strip()


class MemoryStore:
    """Lightweight WAL-mode SQLite store for long-term memories and evolving vibes."""

    def __init__(self, db_path: str | Path = "data/uncaps.db", *, max_memories_per_guild: int = 500) -> None:
        self._db_path = Path(db_path)
        self._max_memories_per_guild = max_memories_per_guild
        if str(self._db_path) != ":memory:":
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._db_path), timeout=10.0)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            if str(self._db_path) != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    guild_id INTEGER NOT NULL,
                    user_id INTEGER,
                    kind TEXT NOT NULL,
                    content TEXT NOT NULL,
                    norm_content TEXT NOT NULL,
                    importance INTEGER NOT NULL DEFAULT 3,
                    keywords TEXT NOT NULL DEFAULT '',
                    hit_count INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    last_used_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_memories_guild
                    ON memories (guild_id, importance DESC, last_used_at DESC);
                CREATE UNIQUE INDEX IF NOT EXISTS idx_memories_dedup
                    ON memories (guild_id, norm_content);

                CREATE TABLE IF NOT EXISTS user_profiles (
                    guild_id INTEGER NOT NULL,
                    user_id INTEGER NOT NULL,
                    display_name TEXT NOT NULL,
                    interaction_count INTEGER NOT NULL DEFAULT 0,
                    joke_count INTEGER NOT NULL DEFAULT 0,
                    serious_count INTEGER NOT NULL DEFAULT 0,
                    question_count INTEGER NOT NULL DEFAULT 0,
                    last_seen_at REAL NOT NULL,
                    PRIMARY KEY (guild_id, user_id)
                );

                CREATE TABLE IF NOT EXISTS guild_state (
                    guild_id INTEGER PRIMARY KEY,
                    total_interactions INTEGER NOT NULL DEFAULT 0,
                    total_jokes INTEGER NOT NULL DEFAULT 0,
                    top_keywords_json TEXT NOT NULL DEFAULT '{}',
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS channel_modes (
                    channel_id INTEGER PRIMARY KEY,
                    mode TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
                """
            )

    def close(self) -> None:
        self._conn.close()

    @staticmethod
    def _row_to_memory(row: sqlite3.Row) -> MemoryRecord:
        raw_kw = row["keywords"] or ""
        kw = tuple(k for k in raw_kw.split(",") if k)
        return MemoryRecord(
            id=int(row["id"]),
            guild_id=int(row["guild_id"]),
            user_id=int(row["user_id"]) if row["user_id"] is not None else None,
            kind=str(row["kind"]),
            content=str(row["content"]),
            importance=int(row["importance"]),
            keywords=kw,
            hit_count=int(row["hit_count"]),
            created_at=float(row["created_at"]),
            last_used_at=float(row["last_used_at"]),
        )

    def add_memory(
        self,
        guild_id: int,
        content: str,
        *,
        kind: str = "fact",
        importance: int = 3,
        user_id: int | None = None,
    ) -> MemoryRecord | None:
        """Save or reinforce an important memory; skips empty/sensitive content."""
        cleaned = " ".join(content.split()).strip()
        if len(cleaned) < 4 or looks_sensitive(cleaned):
            return None
        cleaned = cleaned[:260]
        norm = _normalize(cleaned)
        clamped_imp = max(1, min(5, int(importance)))
        keywords = ",".join(extract_keywords(cleaned, limit=16))
        now = time.time()

        with self._conn:
            existing = self._conn.execute(
                "SELECT * FROM memories WHERE guild_id = ? AND norm_content = ?",
                (guild_id, norm),
            ).fetchone()
            if existing is not None:
                new_imp = max(int(existing["importance"]), clamped_imp)
                self._conn.execute(
                    """
                    UPDATE memories
                    SET importance = ?, last_used_at = ?, hit_count = hit_count + 1
                    WHERE id = ?
                    """,
                    (new_imp, now, existing["id"]),
                )
                row = self._conn.execute(
                    "SELECT * FROM memories WHERE id = ?",
                    (existing["id"],),
                ).fetchone()
                return self._row_to_memory(row)

            cursor = self._conn.execute(
                """
                INSERT INTO memories (
                    guild_id, user_id, kind, content, norm_content,
                    importance, keywords, hit_count, created_at, last_used_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (guild_id, user_id, kind, cleaned, norm, clamped_imp, keywords, now, now),
            )
            mem_id = cursor.lastrowid
            self._prune_guild(guild_id, keep_id=mem_id)
            row = self._conn.execute("SELECT * FROM memories WHERE id = ?", (mem_id,)).fetchone()
            return self._row_to_memory(row)

    def _prune_guild(self, guild_id: int, *, keep_id: int) -> None:
        """Drop the weakest older memories once over the cap (never the one just added)."""
        count_row = self._conn.execute(
            "SELECT COUNT(*) AS cnt FROM memories WHERE guild_id = ?",
            (guild_id,),
        ).fetchone()
        overflow = int(count_row["cnt"]) - self._max_memories_per_guild
        if overflow <= 0:
            return
        self._conn.execute(
            """
            DELETE FROM memories
            WHERE id IN (
                SELECT id FROM memories
                WHERE guild_id = ? AND id != ?
                ORDER BY importance ASC, hit_count ASC, last_used_at ASC
                LIMIT ?
            )
            """,
            (guild_id, keep_id, overflow),
        )

    def search_memories(
        self,
        guild_id: int,
        query: str,
        *,
        user_id: int | None = None,
        about_user_ids: Iterable[int] = (),
        limit: int = 6,
    ) -> list[MemoryRecord]:
        """Retrieve the most relevant memories using keyword overlap, importance, and recency.

        Notes about a particular person are only returned when that person is the
        one asking (``user_id``) or is listed in ``about_user_ids``.
        """
        people = {uid for uid in (user_id, *about_user_ids) if uid is not None}
        person_filter = f"OR user_id IN ({','.join('?' for _ in people)})" if people else ""
        rows = self._conn.execute(
            f"""
            SELECT * FROM memories
            WHERE guild_id = ? AND (user_id IS NULL {person_filter})
            ORDER BY importance DESC, last_used_at DESC
            LIMIT 200
            """,
            (guild_id, *people),
        ).fetchall()
        if not rows:
            return []

        query_kw = set(extract_keywords(query, limit=16))
        now = time.time()
        scored: list[tuple[float, MemoryRecord]] = []

        for row in rows:
            rec = self._row_to_memory(row)
            rec_kw = set(rec.keywords)
            overlap = len(query_kw & rec_kw) if query_kw else 0
            age_days = max(0.0, (now - rec.last_used_at) / 86400.0)
            recency_bonus = 1.0 / (1.0 + age_days * 0.15)
            user_bonus = 1.8 if (user_id is not None and rec.user_id == user_id) else 0.0
            score = (overlap * 3.0) + (rec.importance * 0.9) + recency_bonus + user_bonus
            # Include high-importance or matching memories even when query has no overlap.
            if overlap > 0 or user_bonus > 0 or rec.importance >= 4:
                scored.append((score, rec))

        if not scored:
            scored = [(rec.importance, self._row_to_memory(r)) for r in rows[:limit] if (rec := self._row_to_memory(r))]

        scored.sort(key=lambda item: item[0], reverse=True)
        selected = [rec for _, rec in scored[:limit]]

        if selected:
            ids = [m.id for m in selected]
            placeholders = ",".join("?" for _ in ids)
            with self._conn:
                self._conn.execute(
                    f"UPDATE memories SET hit_count = hit_count + 1, last_used_at = ? WHERE id IN ({placeholders})",
                    [now, *ids],
                )
        return selected

    def list_memories(
        self,
        guild_id: int,
        *,
        user_id: int | None = None,
        limit: int = 15,
    ) -> list[MemoryRecord]:
        if user_id is not None:
            rows = self._conn.execute(
                """
                SELECT * FROM memories
                WHERE guild_id = ? AND user_id = ?
                ORDER BY importance DESC, last_used_at DESC
                LIMIT ?
                """,
                (guild_id, user_id, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT * FROM memories
                WHERE guild_id = ?
                ORDER BY importance DESC, last_used_at DESC
                LIMIT ?
                """,
                (guild_id, limit),
            ).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def get_memory(self, guild_id: int, memory_id: int) -> MemoryRecord | None:
        row = self._conn.execute(
            "SELECT * FROM memories WHERE guild_id = ? AND id = ?",
            (guild_id, memory_id),
        ).fetchone()
        return self._row_to_memory(row) if row is not None else None

    def delete_memory(self, guild_id: int, memory_id: int) -> bool:
        with self._conn:
            cursor = self._conn.execute(
                "DELETE FROM memories WHERE guild_id = ? AND id = ?",
                (guild_id, memory_id),
            )
            return cursor.rowcount > 0

    def record_interaction(
        self,
        guild_id: int,
        user_id: int,
        display_name: str,
        *,
        tone: str,
        keywords: tuple[str, ...],
    ) -> None:
        """Update evolving per-user and per-guild interaction patterns."""
        now = time.time()
        joke_inc = 1 if tone in ("joke", "sarcasm") else 0
        serious_inc = 1 if tone == "serious" else 0
        question_inc = 1 if tone == "question" else 0

        with self._conn:
            self._conn.execute(
                """
                INSERT INTO user_profiles (
                    guild_id, user_id, display_name, interaction_count,
                    joke_count, serious_count, question_count, last_seen_at
                )
                VALUES (?, ?, ?, 1, ?, ?, ?, ?)
                ON CONFLICT(guild_id, user_id) DO UPDATE SET
                    display_name = excluded.display_name,
                    interaction_count = interaction_count + 1,
                    joke_count = joke_count + excluded.joke_count,
                    serious_count = serious_count + excluded.serious_count,
                    question_count = question_count + excluded.question_count,
                    last_seen_at = excluded.last_seen_at
                """,
                (guild_id, user_id, display_name[:64], joke_inc, serious_inc, question_inc, now),
            )

            existing = self._conn.execute(
                "SELECT total_interactions, total_jokes, top_keywords_json FROM guild_state WHERE guild_id = ?",
                (guild_id,),
            ).fetchone()
            counter: Counter[str] = Counter()
            total_interactions = 1
            total_jokes = joke_inc
            if existing is not None:
                total_interactions = int(existing["total_interactions"]) + 1
                total_jokes = int(existing["total_jokes"]) + joke_inc
                try:
                    raw_map = json.loads(existing["top_keywords_json"] or "{}")
                    if isinstance(raw_map, dict):
                        counter.update({str(k): int(v) for k, v in raw_map.items()})
                except (ValueError, TypeError):
                    pass

            for kw in keywords:
                counter[kw] += 1
            trimmed = dict(counter.most_common(_MAX_TOP_KEYWORDS))

            self._conn.execute(
                """
                INSERT INTO guild_state (
                    guild_id, total_interactions, total_jokes, top_keywords_json, updated_at
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(guild_id) DO UPDATE SET
                    total_interactions = excluded.total_interactions,
                    total_jokes = excluded.total_jokes,
                    top_keywords_json = excluded.top_keywords_json,
                    updated_at = excluded.updated_at
                """,
                (guild_id, total_interactions, total_jokes, json.dumps(trimmed), now),
            )

    def get_user_stats(self, guild_id: int, user_id: int) -> UserStats | None:
        row = self._conn.execute(
            "SELECT * FROM user_profiles WHERE guild_id = ? AND user_id = ?",
            (guild_id, user_id),
        ).fetchone()
        if row is None:
            return None
        return UserStats(
            guild_id=int(row["guild_id"]),
            user_id=int(row["user_id"]),
            display_name=str(row["display_name"]),
            interaction_count=int(row["interaction_count"]),
            joke_count=int(row["joke_count"]),
            serious_count=int(row["serious_count"]),
            question_count=int(row["question_count"]),
            last_seen_at=float(row["last_seen_at"]),
        )

    def get_guild_stats(self, guild_id: int) -> GuildStats:
        row = self._conn.execute(
            "SELECT * FROM guild_state WHERE guild_id = ?",
            (guild_id,),
        ).fetchone()
        mem_row = self._conn.execute(
            "SELECT COUNT(*) AS cnt FROM memories WHERE guild_id = ?",
            (guild_id,),
        ).fetchone()
        mem_count = int(mem_row["cnt"]) if mem_row else 0
        if row is None:
            return GuildStats(
                guild_id=guild_id,
                total_interactions=0,
                total_jokes=0,
                top_keywords=(),
                memory_count=mem_count,
            )
        top_kw: list[tuple[str, int]] = []
        try:
            raw_map = json.loads(row["top_keywords_json"] or "{}")
            if isinstance(raw_map, dict):
                top_kw = sorted(
                    ((str(k), int(v)) for k, v in raw_map.items()),
                    key=lambda item: item[1],
                    reverse=True,
                )[:10]
        except (ValueError, TypeError):
            pass
        return GuildStats(
            guild_id=guild_id,
            total_interactions=int(row["total_interactions"]),
            total_jokes=int(row["total_jokes"]),
            top_keywords=tuple(top_kw),
            memory_count=mem_count,
        )

    def set_channel_mode(self, channel_id: int, mode: str) -> None:
        """Persist a channel's engagement mode ('smart', 'on', or 'off')."""
        if mode not in ("smart", "on", "off"):
            raise ValueError(f"Invalid channel mode: {mode}")
        now = time.time()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO channel_modes (channel_id, mode, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(channel_id) DO UPDATE SET
                    mode = excluded.mode,
                    updated_at = excluded.updated_at
                """,
                (channel_id, mode, now),
            )

    def get_channel_mode(self, channel_id: int) -> str | None:
        """Return persisted engagement mode for a channel, or None if unset."""
        row = self._conn.execute(
            "SELECT mode FROM channel_modes WHERE channel_id = ?",
            (channel_id,),
        ).fetchone()
        if row is None:
            return None
        mode = str(row["mode"])
        return mode if mode in ("smart", "on", "off") else None
