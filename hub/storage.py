"""hub.storage: durable SQLite-backed storage for the spoke registry.

Before this, hub.registry.SpokeRegistry held everything (which devices are
paired/connected, and their recent conversation feed) purely in a
`dict`/`threading.Lock` in process memory: restarting the hub process (a
crash, an update, a reboot) silently dropped every spoke's known state and
its last-200-turns feed with no way to recover it.

This module makes that durable: one shared SQLite file
(`data/hub_registry.sqlite3`), two tables (`spokes`, `conversation_turns`),
write-through on every registry mutation, and a `load_*` pair used once at
startup to repopulate an empty in-memory SpokeRegistry. Mirrors the existing
convention in memory/storage/persistence.py ("share one SQLite connection,
make it additive/opt-in so existing callers are unaffected").
"""
from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

from .models import ConversationTurn, SpokeInfo
from config.app_paths import data_root

_DEFAULT_DB_PATH = data_root() / "data" / "hub_registry.sqlite3"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS spokes (
    spoke_id TEXT PRIMARY KEY,
    nickname TEXT NOT NULL,
    platform TEXT NOT NULL,
    sam_version TEXT NOT NULL,
    connected_at REAL NOT NULL,
    last_seen REAL NOT NULL,
    consented INTEGER NOT NULL DEFAULT 0,
    streaming_feed INTEGER NOT NULL DEFAULT 0,
    streaming_screen INTEGER NOT NULL DEFAULT 0,
    cpu_pct REAL NOT NULL DEFAULT 0,
    ram_pct REAL NOT NULL DEFAULT 0,
    disk_pct REAL NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS conversation_turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    spoke_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    timestamp REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_turns_spoke ON conversation_turns(spoke_id, id);
"""

# Keep this in sync with SpokeRegistry's in-memory cap (hub/registry.py) --
# there is no value in persisting more history than the in-memory feed ever
# exposes to callers.
MAX_TURNS_PER_SPOKE = 200


class HubPersistence:
    """Thin, thread-safe wrapper around one SQLite connection. Safe to share
    across the registry's own lock since SQLite serializes internally, but
    we still take our own lock to keep read-modify-write sequences (like the
    turn-count trim) atomic from this process's point of view."""

    def __init__(self, db_path: Path | str = _DEFAULT_DB_PATH):
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        with self._conn:
            self._conn.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # -- spokes ------------------------------------------------------------

    def upsert_spoke(self, info: SpokeInfo) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """INSERT INTO spokes
                       (spoke_id, nickname, platform, sam_version, connected_at,
                        last_seen, consented, streaming_feed, streaming_screen,
                        cpu_pct, ram_pct, disk_pct)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(spoke_id) DO UPDATE SET
                       nickname=excluded.nickname, platform=excluded.platform,
                       sam_version=excluded.sam_version, connected_at=excluded.connected_at,
                       last_seen=excluded.last_seen, consented=excluded.consented,
                       streaming_feed=excluded.streaming_feed, streaming_screen=excluded.streaming_screen,
                       cpu_pct=excluded.cpu_pct, ram_pct=excluded.ram_pct, disk_pct=excluded.disk_pct""",
                (info.spoke_id, info.nickname, info.platform, info.sam_version,
                 info.connected_at, info.last_seen, int(info.consented),
                 int(info.streaming_feed), int(info.streaming_screen),
                 info.cpu_pct, info.ram_pct, info.disk_pct),
            )

    def delete_spoke(self, spoke_id: str) -> None:
        """Called on graceful unregister. Deliberately does NOT delete that
        spoke's conversation_turns -- a disconnect isn't "forget this
        device happened," and the feed is still worth having if/when the
        same device_id reconnects."""
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM spokes WHERE spoke_id=?", (spoke_id,))

    def load_all_spokes(self) -> list[SpokeInfo]:
        with self._lock:
            rows = self._conn.execute(
                """SELECT spoke_id, nickname, platform, sam_version, connected_at,
                          last_seen, consented, streaming_feed, streaming_screen,
                          cpu_pct, ram_pct, disk_pct FROM spokes"""
            ).fetchall()
        return [
            SpokeInfo(
                spoke_id=r[0], nickname=r[1], platform=r[2], sam_version=r[3],
                connected_at=r[4], last_seen=r[5], consented=bool(r[6]),
                streaming_feed=bool(r[7]), streaming_screen=bool(r[8]),
                cpu_pct=r[9], ram_pct=r[10], disk_pct=r[11],
            )
            for r in rows
        ]

    # -- conversation turns --------------------------------------------------

    def add_turn(self, turn: ConversationTurn) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO conversation_turns (spoke_id, role, content, timestamp) VALUES (?,?,?,?)",
                (turn.spoke_id, turn.role, turn.content, turn.timestamp),
            )
            # Trim to the same cap the in-memory feed enforces, oldest first,
            # so the DB never grows unbounded across a long-lived hub process.
            self._conn.execute(
                """DELETE FROM conversation_turns WHERE spoke_id=? AND id NOT IN (
                       SELECT id FROM conversation_turns WHERE spoke_id=?
                       ORDER BY id DESC LIMIT ?)""",
                (turn.spoke_id, turn.spoke_id, MAX_TURNS_PER_SPOKE),
            )

    def load_feed(self, spoke_id: str) -> list[ConversationTurn]:
        with self._lock:
            rows = self._conn.execute(
                """SELECT spoke_id, role, content, timestamp FROM conversation_turns
                   WHERE spoke_id=? ORDER BY id ASC""",
                (spoke_id,),
            ).fetchall()
        return [ConversationTurn(spoke_id=r[0], role=r[1], content=r[2], timestamp=r[3]) for r in rows]

    def load_all_feeds(self) -> dict[str, list[ConversationTurn]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT spoke_id, role, content, timestamp FROM conversation_turns ORDER BY spoke_id, id ASC"
            ).fetchall()
        feeds: dict[str, list[ConversationTurn]] = {}
        for r in rows:
            feeds.setdefault(r[0], []).append(ConversationTurn(spoke_id=r[0], role=r[1], content=r[2], timestamp=r[3]))
        return feeds
