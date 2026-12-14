"""Rating-based interaction curation store for repeatable model fine-tuning.

Stores rated user/assistant turns in SQLite (`data/curation.db`) and mirrors
curated turns (`rating >= 4` or explicitly curated) to an append-only JSONL
file (`data/curated_turns.jsonl`). Supports exporting SFT (ChatML) and DPO
preference datasets repeatedly across future fine-tuning rounds while tracking
how many times each entry has been exported.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from contextlib import closing
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from config.app_paths import data_root


@dataclass(slots=True)
class CuratedEntry:
    entry_id: str
    user_prompt: str
    assistant_response: str
    rating: int  # 1..5
    session_id: str = ""
    message_id: str = ""
    task_type: str = "chat"  # chat | basic | multi_step | advanced | proactive
    model_used: str = ""
    tools_used: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    feedback_note: str = ""
    system_context: str = ""
    curated: bool = False
    created_at: float = field(default_factory=time.time)
    export_count: int = 0
    last_exported_at: float | None = None

    def to_sft_record(self) -> dict[str, Any]:
        messages: list[dict[str, str]] = []
        if self.system_context.strip():
            messages.append({"role": "system", "content": self.system_context.strip()})
        messages.append({"role": "user", "content": self.user_prompt})
        messages.append({"role": "assistant", "content": self.assistant_response})
        return {
            "messages": messages,
            "metadata": {
                "entry_id": self.entry_id,
                "rating": self.rating,
                "task_type": self.task_type,
                "model_used": self.model_used,
                "tools_used": list(self.tools_used),
                "tags": list(self.tags),
                "curated": self.curated,
                "created_at": self.created_at,
                "export_count": self.export_count,
            },
        }


class CurationStore:
    """Thread-safe SQLite + JSONL store for rated & curated training turns."""

    def __init__(
        self,
        db_path: Path | None = None,
        jsonl_path: Path | None = None,
    ) -> None:
        base = data_root() / "data"
        base.mkdir(parents=True, exist_ok=True)
        self.db_path = Path(db_path) if db_path else (base / "curation.db")
        self.jsonl_path = Path(jsonl_path) if jsonl_path else (base / "curated_turns.jsonl")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS curated_entries (
                    entry_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL DEFAULT '',
                    message_id TEXT NOT NULL DEFAULT '',
                    user_prompt TEXT NOT NULL,
                    assistant_response TEXT NOT NULL,
                    system_context TEXT NOT NULL DEFAULT '',
                    rating INTEGER NOT NULL,
                    task_type TEXT NOT NULL DEFAULT 'chat',
                    model_used TEXT NOT NULL DEFAULT '',
                    tools_used TEXT NOT NULL DEFAULT '[]',
                    tags TEXT NOT NULL DEFAULT '[]',
                    feedback_note TEXT NOT NULL DEFAULT '',
                    curated INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    export_count INTEGER NOT NULL DEFAULT 0,
                    last_exported_at REAL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_curated_rating ON curated_entries(rating, curated)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_curated_session ON curated_entries(session_id, created_at)"
            )
            conn.commit()

    def record_rating(
        self,
        *,
        user_prompt: str,
        assistant_response: str,
        rating: int,
        session_id: str = "",
        message_id: str = "",
        task_type: str = "chat",
        model_used: str = "",
        tools_used: list[str] | None = None,
        tags: list[str] | None = None,
        feedback_note: str = "",
        system_context: str = "",
        curated: bool | None = None,
        entry_id: str | None = None,
    ) -> CuratedEntry:
        clean_rating = max(1, min(5, int(rating)))
        prompt = (user_prompt or "").strip()
        response = (assistant_response or "").strip()
        if not prompt or not response:
            raise ValueError("Both user_prompt and assistant_response must be non-empty.")

        is_curated = (clean_rating >= 4) if curated is None else bool(curated)
        eid = entry_id or f"cur-{uuid.uuid4().hex[:12]}"
        now = time.time()
        entry = CuratedEntry(
            entry_id=eid,
            session_id=session_id,
            message_id=message_id,
            user_prompt=prompt,
            assistant_response=response,
            system_context=system_context,
            rating=clean_rating,
            task_type=(task_type or "chat").strip() or "chat",
            model_used=(model_used or "").strip(),
            tools_used=list(tools_used or []),
            tags=list(tags or []),
            feedback_note=(feedback_note or "").strip(),
            curated=is_curated,
            created_at=now,
            export_count=0,
            last_exported_at=None,
        )

        with self._lock:
            with closing(self._connect()) as conn:
                if entry_id is None and session_id and message_id:
                    existing_row = conn.execute(
                        "SELECT entry_id, export_count, last_exported_at FROM curated_entries WHERE session_id = ? AND message_id = ?",
                        (session_id, message_id),
                    ).fetchone()
                else:
                    existing_row = conn.execute(
                        "SELECT entry_id, export_count, last_exported_at FROM curated_entries WHERE entry_id = ?",
                        (entry.entry_id,),
                    ).fetchone()
                if existing_row is not None:
                    entry.entry_id = existing_row["entry_id"]
                    entry.export_count = int(existing_row["export_count"])
                    entry.last_exported_at = existing_row["last_exported_at"]
                conn.execute(
                    """
                    INSERT INTO curated_entries (
                        entry_id, session_id, message_id, user_prompt, assistant_response,
                        system_context, rating, task_type, model_used, tools_used, tags,
                        feedback_note, curated, created_at, export_count, last_exported_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(entry_id) DO UPDATE SET
                        user_prompt = excluded.user_prompt,
                        assistant_response = excluded.assistant_response,
                        system_context = excluded.system_context,
                        rating = excluded.rating,
                        task_type = excluded.task_type,
                        model_used = excluded.model_used,
                        tools_used = excluded.tools_used,
                        tags = excluded.tags,
                        feedback_note = excluded.feedback_note,
                        curated = excluded.curated
                    """,
                    (
                        entry.entry_id,
                        entry.session_id,
                        entry.message_id,
                        entry.user_prompt,
                        entry.assistant_response,
                        entry.system_context,
                        entry.rating,
                        entry.task_type,
                        entry.model_used,
                        json.dumps(entry.tools_used),
                        json.dumps(entry.tags),
                        entry.feedback_note,
                        1 if entry.curated else 0,
                        entry.created_at,
                        entry.export_count,
                        entry.last_exported_at,
                    ),
                )
                conn.commit()
            if entry.curated:
                with self.jsonl_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry.to_sft_record(), ensure_ascii=False) + "\n")
        return entry

    @staticmethod
    def _row_to_entry(row: sqlite3.Row) -> CuratedEntry:
        return CuratedEntry(
            entry_id=row["entry_id"],
            session_id=row["session_id"],
            message_id=row["message_id"],
            user_prompt=row["user_prompt"],
            assistant_response=row["assistant_response"],
            system_context=row["system_context"],
            rating=int(row["rating"]),
            task_type=row["task_type"],
            model_used=row["model_used"],
            tools_used=json.loads(row["tools_used"] or "[]"),
            tags=json.loads(row["tags"] or "[]"),
            feedback_note=row["feedback_note"],
            curated=bool(row["curated"]),
            created_at=float(row["created_at"]),
            export_count=int(row["export_count"]),
            last_exported_at=row["last_exported_at"],
        )

    def get_entry(self, entry_id: str) -> CuratedEntry | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM curated_entries WHERE entry_id = ?",
                (entry_id,),
            ).fetchone()
            return self._row_to_entry(row) if row else None

    def list_entries(
        self,
        *,
        min_rating: int | None = None,
        curated_only: bool = False,
        task_type: str | None = None,
        limit: int = 100,
    ) -> list[CuratedEntry]:
        clauses: list[str] = []
        params: list[Any] = []
        if min_rating is not None:
            clauses.append("rating >= ?")
            params.append(int(min_rating))
        if curated_only:
            clauses.append("curated = 1")
        if task_type:
            clauses.append("task_type = ?")
            params.append(task_type)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM curated_entries {where} ORDER BY created_at DESC LIMIT ?"
        params.append(max(1, int(limit)))
        with self._lock, self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [self._row_to_entry(r) for r in rows]

    def stats(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM curated_entries").fetchone()[0]
            curated = conn.execute("SELECT COUNT(*) FROM curated_entries WHERE curated = 1").fetchone()[0]
            avg_row = conn.execute("SELECT AVG(rating) FROM curated_entries").fetchone()[0]
            exports_row = conn.execute("SELECT COALESCE(SUM(export_count), 0) FROM curated_entries").fetchone()[0]
            by_rating = {
                str(r["rating"]): int(r["cnt"])
                for r in conn.execute(
                    "SELECT rating, COUNT(*) AS cnt FROM curated_entries GROUP BY rating ORDER BY rating"
                ).fetchall()
            }
            by_task_type = {
                r["task_type"]: int(r["cnt"])
                for r in conn.execute(
                    "SELECT task_type, COUNT(*) AS cnt FROM curated_entries GROUP BY task_type"
                ).fetchall()
            }
        return {
            "total": int(total),
            "curated": int(curated),
            "avg_rating": round(float(avg_row), 2) if avg_row is not None else 0.0,
            "by_rating": by_rating,
            "by_task_type": by_task_type,
            "total_exports": int(exports_row),
            "db_path": str(self.db_path),
            "jsonl_path": str(self.jsonl_path),
        }

    def export_sft_jsonl(
        self,
        output_path: Path | None = None,
        *,
        min_rating: int = 4,
        curated_only: bool = True,
        include_previously_exported: bool = True,
        mark_exported: bool = True,
    ) -> dict[str, Any]:
        """Export curated entries as SFT ChatML JSONL for repeatable fine-tuning."""
        target = Path(output_path) if output_path else (data_root() / "data" / "sft_curated_export.jsonl")
        target.parent.mkdir(parents=True, exist_ok=True)
        clauses = ["rating >= ?"]
        params: list[Any] = [int(min_rating)]
        if curated_only:
            clauses.append("curated = 1")
        if not include_previously_exported:
            clauses.append("export_count = 0")
        sql = f"SELECT * FROM curated_entries WHERE {' AND '.join(clauses)} ORDER BY rating DESC, created_at ASC"

        exported_ids: list[str] = []
        now = time.time()
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(sql, params).fetchall()
                entries = [self._row_to_entry(r) for r in rows]
            with target.open("w", encoding="utf-8") as fh:
                for entry in entries:
                    fh.write(json.dumps(entry.to_sft_record(), ensure_ascii=False) + "\n")
                    exported_ids.append(entry.entry_id)
            if mark_exported and exported_ids:
                with self._connect() as conn:
                    conn.executemany(
                        "UPDATE curated_entries SET export_count = export_count + 1, last_exported_at = ? WHERE entry_id = ?",
                        [(now, eid) for eid in exported_ids],
                    )
                    conn.commit()
        return {
            "output_path": str(target),
            "count": len(exported_ids),
            "min_rating": int(min_rating),
            "reused_dataset": include_previously_exported,
        }

    def export_dpo_pairs(
        self,
        output_path: Path | None = None,
        *,
        min_chosen_rating: int = 4,
        max_rejected_rating: int = 2,
    ) -> dict[str, Any]:
        """Export DPO preference pairs where the same prompt has both high and low ratings."""
        target = Path(output_path) if output_path else (data_root() / "data" / "dpo_curated_pairs.jsonl")
        target.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM curated_entries ORDER BY created_at DESC"
                ).fetchall()
            entries = [self._row_to_entry(r) for r in rows]
            by_prompt: dict[str, list[CuratedEntry]] = {}
            for e in entries:
                by_prompt.setdefault(e.user_prompt.strip().lower(), []).append(e)

            pairs: list[dict[str, Any]] = []
            for group in by_prompt.values():
                chosen = [e for e in group if e.rating >= min_chosen_rating]
                rejected = [e for e in group if e.rating <= max_rejected_rating]
                for c in chosen:
                    for r in rejected:
                        pairs.append({
                            "prompt": c.user_prompt,
                            "chosen": c.assistant_response,
                            "rejected": r.assistant_response,
                            "chosen_rating": c.rating,
                            "rejected_rating": r.rating,
                            "task_type": c.task_type,
                        })
            with target.open("w", encoding="utf-8") as fh:
                for p in pairs:
                    fh.write(json.dumps(p, ensure_ascii=False) + "\n")
        return {"output_path": str(target), "count": len(pairs)}


_DEFAULT_STORE: CurationStore | None = None
_DEFAULT_LOCK = threading.Lock()


def get_default_curation_store() -> CurationStore:
    global _DEFAULT_STORE
    if _DEFAULT_STORE is None:
        with _DEFAULT_LOCK:
            if _DEFAULT_STORE is None:
                _DEFAULT_STORE = CurationStore()
    return _DEFAULT_STORE
