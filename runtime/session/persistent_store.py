"""Persistent cross-device conversation & shared context store (Phase 7).

Ensures SAM Desktop and SAM Mobile act as two interfaces to ONE shared SAM
identity, preserving conversation turns across restarts and synchronizing
context by persistent event_id with duplicate detection.
"""
from __future__ import annotations

import contextlib
import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Generator

from config.app_paths import data_root


class PersistentSessionStore:
    """Thread-safe SQLite store for unified cross-device conversation history."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path else (data_root() / "data" / "sessions.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    @contextlib.contextmanager
    def _conn(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(str(self.db_path), timeout=20.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock, self._conn() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS shared_turns (
                    event_id TEXT PRIMARY KEY,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    device_id TEXT,
                    source_surface TEXT DEFAULT 'desktop',
                    timestamp REAL NOT NULL,
                    metadata_json TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_shared_turns_ts ON shared_turns(timestamp);
            """)

    def append_turn(
        self,
        *,
        role: str,
        content: str,
        event_id: str | None = None,
        device_id: str | None = None,
        source_surface: str = "desktop",
        timestamp: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[bool, str]:
        """Append a turn idempotently by event_id. Returns (inserted, event_id)."""
        eid = event_id or f"turn_{uuid.uuid4().hex[:16]}"
        ts = time.time() if timestamp is None else float(timestamp)
        meta_json = json.dumps(metadata or {})
        with self._lock, self._conn() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO shared_turns
                    (event_id, role, content, device_id, source_surface, timestamp, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (eid, role, content, device_id, source_surface, ts, meta_json),
            )
            return cur.rowcount > 0, eid

    def get_recent_turns(self, *, limit: int = 50, since_ts: float = 0.0) -> list[dict[str, Any]]:
        with self._lock, self._conn() as conn:
            rows = conn.execute(
                """
                SELECT event_id, role, content, device_id, source_surface, timestamp, metadata_json
                FROM shared_turns
                WHERE timestamp >= ?
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (since_ts, max(1, min(limit, 500))),
            ).fetchall()
        out = []
        for r in reversed(rows):
            try:
                meta = json.loads(r["metadata_json"]) if r["metadata_json"] else {}
            except Exception:
                meta = {}
            out.append({
                "event_id": r["event_id"],
                "role": r["role"],
                "content": r["content"],
                "device_id": r["device_id"],
                "source_surface": r["source_surface"],
                "timestamp": r["timestamp"],
                "metadata": meta,
            })
        return out


_shared_store: PersistentSessionStore | None = None


def get_shared_session_store() -> PersistentSessionStore:
    global _shared_store
    if _shared_store is None:
        _shared_store = PersistentSessionStore()
    return _shared_store
