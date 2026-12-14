"""SQLite persistence and tamper-evident checkpointing for TaskEngine."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from config.app_paths import data_root

from .models import TaskPriority, TaskRecord, TaskState


_ACTIVE_STATES = {
    TaskState.RECEIVED.value,
    TaskState.PLANNING.value,
    TaskState.READY.value,
    TaskState.EXECUTING.value,
    TaskState.AWAITING_APPROVAL.value,
    TaskState.PAUSED.value,
    TaskState.VERIFYING.value,
}

_PRIORITY_TO_INT = {
    TaskPriority.LOW.value: 1,
    TaskPriority.NORMAL.value: 2,
    TaskPriority.HIGH.value: 3,
    TaskPriority.CRITICAL.value: 4,
}
_INT_TO_PRIORITY = {v: k for k, v in _PRIORITY_TO_INT.items()}


class SQLiteTaskStore:
    """Durable SQLite store for tasks and SHA-256-verified checkpoints."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        if db_path is None:
            db_path = data_root() / "data" / "tasks.db"
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY,
                    parent_id TEXT,
                    objective TEXT NOT NULL,
                    description TEXT,
                    status TEXT NOT NULL,
                    priority INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    plan_json TEXT,
                    dependencies_json TEXT,
                    assigned_worker TEXT,
                    permissions_json TEXT,
                    risk_level TEXT,
                    budget_json TEXT,
                    expected_result TEXT,
                    observed_result_json TEXT,
                    evidence_json TEXT,
                    retry_count INTEGER DEFAULT 0,
                    checkpoint_id TEXT,
                    error TEXT,
                    metadata_json TEXT,
                    conversation_id TEXT,
                    execution_owner TEXT DEFAULT 'task_engine',
                    current_step INTEGER DEFAULT 0,
                    approval_records_json TEXT,
                    execution_history_json TEXT,
                    final_outcome TEXT,
                    version INTEGER DEFAULT 1
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS checkpoints (
                    checkpoint_id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    step_number INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    state_json TEXT NOT NULL,
                    checksum TEXT NOT NULL,
                    FOREIGN KEY (task_id) REFERENCES tasks(task_id)
                )
                """
            )

    @staticmethod
    def _row_to_task(row: sqlite3.Row) -> TaskRecord:
        raw_status = str(row["status"] or TaskState.RECEIVED.value).lower()
        try:
            status = TaskState(raw_status)
        except ValueError:
            status = TaskState.RECEIVED
        raw_prio = row["priority"]
        if isinstance(raw_prio, int):
            priority = _INT_TO_PRIORITY.get(raw_prio, TaskPriority.NORMAL.value)
        else:
            priority = str(raw_prio or TaskPriority.NORMAL.value)

        obs_raw = row["observed_result_json"]
        observed = ""
        if obs_raw:
            try:
                parsed = json.loads(obs_raw)
                observed = parsed if isinstance(parsed, str) else json.dumps(parsed)
            except Exception:
                observed = str(obs_raw)

        evidence = []
        if row["evidence_json"]:
            try:
                evidence = list(json.loads(row["evidence_json"]) or [])
            except Exception:
                evidence = []

        metadata = {}
        if row["metadata_json"]:
            try:
                metadata = dict(json.loads(row["metadata_json"]) or {})
            except Exception:
                metadata = {}

        plan = {}
        if "plan_json" in row.keys() and row["plan_json"]:
            try:
                plan = dict(json.loads(row["plan_json"]) or {})
            except Exception:
                plan = {}

        budget = {}
        if "budget_json" in row.keys() and row["budget_json"]:
            try:
                budget = dict(json.loads(row["budget_json"]) or {})
            except Exception:
                budget = {}

        return TaskRecord(
            task_id=row["task_id"],
            objective=row["objective"],
            description=row["description"] or "",
            status=status,
            priority=priority,
            risk_level=row["risk_level"] or "reversible",
            conversation_id=row["conversation_id"] if "conversation_id" in row.keys() else None,
            execution_owner=row["execution_owner"] if "execution_owner" in row.keys() and row["execution_owner"] else "task_engine",
            checkpoint_id=row["checkpoint_id"],
            plan=plan,
            budget=budget,
            evidence=evidence,
            observed_result=observed,
            error=row["error"],
            metadata=metadata,
            created_at=float(row["created_at"] or time.time()),
            updated_at=float(row["updated_at"] or time.time()),
        )

    def save_task(self, task: TaskRecord) -> None:
        task.updated_at = time.time()
        status_val = task.status.value if isinstance(task.status, TaskState) else str(task.status)
        prio_int = _PRIORITY_TO_INT.get(str(task.priority).lower(), 2)
        obs_json = json.dumps(task.observed_result, ensure_ascii=False)
        ev_json = json.dumps(task.evidence, ensure_ascii=False)
        meta_json = json.dumps(task.metadata, ensure_ascii=False)
        plan_json = json.dumps(task.plan, ensure_ascii=False)
        budget_json = json.dumps(task.budget, ensure_ascii=False)
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO tasks (
                    task_id, objective, description, status, priority,
                    created_at, updated_at, risk_level, plan_json, budget_json,
                    observed_result_json, evidence_json, checkpoint_id, error,
                    metadata_json, conversation_id, execution_owner
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(task_id) DO UPDATE SET
                    status = excluded.status,
                    priority = excluded.priority,
                    objective = excluded.objective,
                    description = excluded.description,
                    risk_level = excluded.risk_level,
                    plan_json = excluded.plan_json,
                    budget_json = excluded.budget_json,
                    observed_result_json = excluded.observed_result_json,
                    evidence_json = excluded.evidence_json,
                    checkpoint_id = excluded.checkpoint_id,
                    error = excluded.error,
                    metadata_json = excluded.metadata_json,
                    updated_at = excluded.updated_at
                """,
                (
                    task.task_id,
                    task.objective,
                    task.description,
                    status_val,
                    prio_int,
                    task.created_at,
                    task.updated_at,
                    task.risk_level,
                    plan_json,
                    budget_json,
                    obs_json,
                    ev_json,
                    task.checkpoint_id,
                    task.error,
                    meta_json,
                    task.conversation_id,
                    task.execution_owner,
                ),
            )

    def get_task(self, task_id: str) -> TaskRecord | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_task(row)

    def list_tasks(self, limit: int = 25) -> list[TaskRecord]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM tasks ORDER BY updated_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [self._row_to_task(r) for r in rows]

    def list_active_tasks(self) -> list[TaskRecord]:
        placeholders = ",".join("?" for _ in _ACTIVE_STATES)
        values = tuple(_ACTIVE_STATES) + tuple(s.upper() for s in _ACTIVE_STATES)
        with self._connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM tasks WHERE status IN ({placeholders},{placeholders}) ORDER BY updated_at DESC",
                values,
            ).fetchall()
        return [self._row_to_task(r) for r in rows]

    def create_checkpoint(
        self,
        task_id: str,
        step_number: int,
        state: dict[str, Any],
    ) -> str:
        cp_id = f"cp_{uuid.uuid4().hex[:12]}"
        state_json = json.dumps(state, sort_keys=True, ensure_ascii=False)
        digest = hashlib.sha256(state_json.encode("utf-8")).hexdigest()
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO checkpoints (checkpoint_id, task_id, step_number, created_at, state_json, checksum)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (cp_id, task_id, int(step_number), time.time(), state_json, digest),
            )
        return cp_id

    def restore_checkpoint(self, checkpoint_id: str) -> dict[str, Any]:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT state_json, checksum FROM checkpoints WHERE checkpoint_id = ?",
                (checkpoint_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Checkpoint '{checkpoint_id}' not found.")
        state_json = row["state_json"]
        expected = row["checksum"]
        actual = hashlib.sha256(state_json.encode("utf-8")).hexdigest()
        if actual != expected:
            raise ValueError(f"Checkpoint '{checkpoint_id}' integrity check failed (tampered).")
        return json.loads(state_json)
