"""Durable YouTube Studio job state.

This module owns persistence only. It deliberately does not perform network
publishing or pretend that media generation is complete. Workers can build on
these durable records later without losing work on a SAM restart.
"""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from config.app_paths import data_root


STATUSES = {
    "PLANNED", "RESEARCHING", "SCRIPTING", "GENERATING_AUDIO",
    "GENERATING_VISUALS", "EDITING", "QUALITY_CHECK", "READY",
    "SCHEDULED", "PUBLISHED", "FAILED", "CANCELLED",
}


@dataclass(frozen=True)
class VideoJob:
    id: str
    topic: str
    brief: str
    status: str
    created_at: float
    updated_at: float
    assets: dict
    rights_status: str = "unknown"
    quality_status: str = "pending"
    publish_status: str = "not_published"


class YouTubeJobStore:
    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = Path(db_path or (data_root() / "youtube_studio.db"))
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init()

    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS video_jobs (
                    id TEXT PRIMARY KEY,
                    topic TEXT NOT NULL,
                    brief TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    assets_json TEXT NOT NULL,
                    rights_status TEXT NOT NULL,
                    quality_status TEXT NOT NULL,
                    publish_status TEXT NOT NULL
                )
            """)

    def create(self, *, topic: str, brief: str, assets: dict | None = None) -> VideoJob:
        now = time.time()
        job = VideoJob(
            id=f"yt_{uuid.uuid4().hex[:16]}", topic=topic.strip(), brief=brief.strip(),
            status="PLANNED", created_at=now, updated_at=now,
            assets=assets or {},
        )
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO video_jobs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (job.id, job.topic, job.brief, job.status, job.created_at,
                 job.updated_at, json.dumps(job.assets), job.rights_status,
                 job.quality_status, job.publish_status),
            )
        return job

    def get(self, job_id: str) -> VideoJob | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM video_jobs WHERE id=?", (job_id,)).fetchone()
        return self._row(row) if row else None

    def update_assets(self, job_id: str, assets: dict) -> VideoJob:
        job = self.get(job_id)
        if job is None:
            raise KeyError(job_id)
        merged = dict(job.assets)
        merged.update(assets or {})
        now = time.time()
        with self._connect() as conn:
            conn.execute("UPDATE video_jobs SET assets_json=?, updated_at=? WHERE id=?",
                         (json.dumps(merged), now, job_id))
        return self.get(job_id)  # type: ignore[return-value]

    def update_status(self, job_id: str, status: str, **fields) -> VideoJob:
        if status not in STATUSES:
            raise ValueError(f"unsupported video job status: {status!r}")
        job = self.get(job_id)
        if job is None:
            raise KeyError(job_id)
        allowed = {"rights_status", "quality_status", "publish_status"}
        fields = {k: v for k, v in fields.items() if k in allowed}
        now = time.time()
        assignments = ["status=?", "updated_at=?"]
        values = [status, now]
        for key, value in fields.items():
            assignments.append(f"{key}=?")
            values.append(value)
        values.append(job_id)
        with self._connect() as conn:
            conn.execute(f"UPDATE video_jobs SET {', '.join(assignments)} WHERE id=?", values)
        return self.get(job_id)  # type: ignore[return-value]

    def list(self, *, limit: int = 50) -> list[VideoJob]:
        limit = max(1, min(int(limit), 500))
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM video_jobs ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._row(row) for row in rows]

    @staticmethod
    def _row(row: sqlite3.Row) -> VideoJob:
        return VideoJob(
            id=row["id"], topic=row["topic"], brief=row["brief"], status=row["status"],
            created_at=row["created_at"], updated_at=row["updated_at"],
            assets=json.loads(row["assets_json"]), rights_status=row["rights_status"],
            quality_status=row["quality_status"], publish_status=row["publish_status"],
        )
