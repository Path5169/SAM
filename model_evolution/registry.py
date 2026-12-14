"""Durable model, experiment, artifact, promotion, and rollback governance.

SQLite is intentionally used here: registry writes are small, transactional,
local, and must survive a runtime restart without adding a service dependency.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Iterator


class RegistryError(RuntimeError):
    """Raised when a governance invariant would be violated."""


class ExperimentState(str, Enum):
    CREATED = "created"
    APPROVED = "approved"
    DATASET_READY = "dataset_ready"
    TRAINING = "training"
    EVALUATING = "evaluating"
    VALIDATED = "validated"
    PROMOTION_PENDING = "promotion_pending"
    PROMOTED = "promoted"
    REJECTED = "rejected"
    FAILED = "failed"
    INTERRUPTED = "interrupted"
    CANCELLED = "cancelled"


_TERMINAL = {
    ExperimentState.PROMOTED, ExperimentState.REJECTED, ExperimentState.FAILED,
    ExperimentState.INTERRUPTED, ExperimentState.CANCELLED,
}
_TRANSITIONS = {
    ExperimentState.CREATED: {ExperimentState.APPROVED, ExperimentState.REJECTED, ExperimentState.CANCELLED},
    ExperimentState.APPROVED: {ExperimentState.DATASET_READY, ExperimentState.CANCELLED, ExperimentState.REJECTED},
    ExperimentState.DATASET_READY: {ExperimentState.TRAINING, ExperimentState.CANCELLED, ExperimentState.REJECTED},
    ExperimentState.TRAINING: {ExperimentState.EVALUATING, ExperimentState.FAILED, ExperimentState.INTERRUPTED, ExperimentState.CANCELLED},
    ExperimentState.EVALUATING: {ExperimentState.VALIDATED, ExperimentState.REJECTED, ExperimentState.FAILED, ExperimentState.INTERRUPTED},
    ExperimentState.VALIDATED: {ExperimentState.PROMOTION_PENDING, ExperimentState.REJECTED},
    ExperimentState.PROMOTION_PENDING: {ExperimentState.PROMOTED, ExperimentState.REJECTED, ExperimentState.CANCELLED},
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical(value: dict[str, Any] | None) -> str:
    return json.dumps(value or {}, sort_keys=True, separators=(",", ":"))


class EvolutionRegistry:
    """The sole persistent authority for model-evolution governance state."""

    def __init__(self, db_path: Path | str | None = None, model_store: Path | str | None = None) -> None:
        if db_path is None:
            from config.app_paths import data_root
            db_path = data_root() / "data" / "model_evolution.sqlite3"
        self.db_path = Path(db_path)
        # Keep large mutable artifacts outside the source checkout by default.
        self.model_store = Path(model_store or os.environ.get("SAM_MODEL_STORE") or self.db_path.parents[2] / "SAM-model-store")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.model_store.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _initialize(self) -> None:
        with self._connection() as conn:
            conn.executescript("""
                PRAGMA foreign_keys = ON;
                CREATE TABLE IF NOT EXISTS experiments (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, state TEXT NOT NULL,
                    base_model_id TEXT NOT NULL, dataset_id TEXT, config_json TEXT NOT NULL,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL, failure_reason TEXT
                );
                CREATE TABLE IF NOT EXISTS models (
                    id TEXT PRIMARY KEY, parent_id TEXT REFERENCES models(id),
                    experiment_id TEXT REFERENCES experiments(id), architecture TEXT NOT NULL,
                    base_checkpoint_hash TEXT NOT NULL, tokenizer_id TEXT NOT NULL,
                    quantization TEXT, adapter_metadata_json TEXT NOT NULL,
                    dataset_id TEXT, training_config_json TEXT NOT NULL,
                    evaluation_json TEXT NOT NULL, artifact_path TEXT NOT NULL,
                    artifact_sha256 TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS audit_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, subject_type TEXT NOT NULL,
                    subject_id TEXT NOT NULL, event_type TEXT NOT NULL, actor TEXT NOT NULL,
                    detail_json TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS promotions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, model_id TEXT NOT NULL REFERENCES models(id),
                    previous_model_id TEXT, approved_by TEXT NOT NULL, reason TEXT NOT NULL,
                    created_at TEXT NOT NULL, rolled_back_at TEXT, rollback_to_model_id TEXT
                );
            """)

    def _audit(self, conn: sqlite3.Connection, subject_type: str, subject_id: str, event_type: str,
               actor: str, detail: dict[str, Any] | None = None) -> None:
        conn.execute("INSERT INTO audit_events(subject_type, subject_id, event_type, actor, detail_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                     (subject_type, subject_id, event_type, actor, _canonical(detail), _now()))

    def create_experiment(self, name: str, base_model_id: str, *, config: dict[str, Any] | None = None,
                          actor: str = "system") -> str:
        if not name.strip() or not base_model_id.strip():
            raise RegistryError("Experiment name and base_model_id are required.")
        experiment_id = f"exp_{uuid.uuid4().hex}"
        now = _now()
        with self._connection() as conn:
            conn.execute("INSERT INTO experiments VALUES (?, ?, ?, ?, NULL, ?, ?, ?, NULL)",
                         (experiment_id, name.strip(), ExperimentState.CREATED.value, base_model_id.strip(), _canonical(config), now, now))
            self._audit(conn, "experiment", experiment_id, "evolution.experiment.created", actor, {"name": name, "base_model_id": base_model_id})
        return experiment_id

    def transition_experiment(self, experiment_id: str, target: ExperimentState, *, actor: str,
                              reason: str | None = None, dataset_id: str | None = None) -> dict[str, Any]:
        with self._connection() as conn:
            return self._transition_with_conn(conn, experiment_id, target, actor=actor, reason=reason, dataset_id=dataset_id)

    def _transition_with_conn(self, conn: sqlite3.Connection, experiment_id: str, target: ExperimentState, *, actor: str,
                             reason: str | None = None, dataset_id: str | None = None) -> dict[str, Any]:
        row = conn.execute("SELECT * FROM experiments WHERE id = ?", (experiment_id,)).fetchone()
        if row is None:
            raise RegistryError(f"Unknown experiment: {experiment_id}")
        current = ExperimentState(row["state"])
        if target not in _TRANSITIONS.get(current, set()):
            raise RegistryError(f"Illegal experiment transition: {current.value} -> {target.value}")
        if target is ExperimentState.DATASET_READY and not (dataset_id or row["dataset_id"]):
            raise RegistryError("DATASET_READY requires a recorded dataset_id.")
        if target in {ExperimentState.FAILED, ExperimentState.REJECTED, ExperimentState.INTERRUPTED} and not reason:
            raise RegistryError(f"{target.value} requires a recorded reason.")
        conn.execute("UPDATE experiments SET state=?, dataset_id=COALESCE(?, dataset_id), updated_at=?, failure_reason=? WHERE id=?",
                     (target.value, dataset_id, _now(), reason if target in _TERMINAL else None, experiment_id))
        event = "evolution.dataset.validated" if target is ExperimentState.DATASET_READY else f"evolution.experiment.{target.value}"
        self._audit(conn, "experiment", experiment_id, event, actor, {"from": current.value, "to": target.value, "reason": reason, "dataset_id": dataset_id})
        return dict(conn.execute("SELECT * FROM experiments WHERE id=?", (experiment_id,)).fetchone())

    @staticmethod
    def sha256_file(path: Path | str) -> str:
        source = Path(path)
        if not source.is_file():
            raise RegistryError(f"Artifact does not exist or is not a file: {source}")
        digest = hashlib.sha256()
        with source.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def register_candidate(self, *, experiment_id: str, architecture: str, base_checkpoint_hash: str,
                           tokenizer_id: str, artifact_path: Path | str, dataset_id: str,
                           training_config: dict[str, Any], adapter_metadata: dict[str, Any] | None = None,
                           parent_id: str | None = None, quantization: str | None = None,
                           actor: str = "system") -> str:
        if not architecture or not base_checkpoint_hash or not tokenizer_id or not dataset_id:
            raise RegistryError("Architecture, base checkpoint hash, tokenizer, and dataset are required.")
        artifact = Path(artifact_path).resolve()
        checksum = self.sha256_file(artifact)
        model_id = f"model_{uuid.uuid4().hex}"
        with self._connection() as conn:
            experiment = conn.execute("SELECT state FROM experiments WHERE id=?", (experiment_id,)).fetchone()
            if experiment is None:
                raise RegistryError(f"Unknown experiment: {experiment_id}")
            if ExperimentState(experiment["state"]) not in {ExperimentState.TRAINING, ExperimentState.EVALUATING}:
                raise RegistryError("Candidates may only be registered from TRAINING or EVALUATING experiments.")
            conn.execute("INSERT INTO models VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                         (model_id, parent_id, experiment_id, architecture, base_checkpoint_hash, tokenizer_id, quantization,
                          _canonical(adapter_metadata), dataset_id, _canonical(training_config), "{}", str(artifact), checksum,
                          "candidate", _now()))
            self._audit(conn, "model", model_id, "evolution.candidate.created", actor, {"experiment_id": experiment_id, "sha256": checksum})
        return model_id

    def record_evaluation(self, model_id: str, results: dict[str, Any], *, passed: bool, actor: str) -> None:
        if not results:
            raise RegistryError("Evaluation results cannot be empty.")
        with self._connection() as conn:
            row = conn.execute("SELECT experiment_id, status FROM models WHERE id=?", (model_id,)).fetchone()
            if row is None or not row["experiment_id"]:
                raise RegistryError("Evaluation requires an experiment-backed candidate.")
            self._verify_model_row(row=conn.execute("SELECT * FROM models WHERE id=?", (model_id,)).fetchone())
            conn.execute("UPDATE models SET evaluation_json=?, status=? WHERE id=?", (_canonical(results), "validated" if passed else "rejected", model_id))
            self._audit(conn, "model", model_id, "evolution.evaluation.completed", actor, {"passed": passed, "results": results})
            self._transition_with_conn(conn, row["experiment_id"], ExperimentState.VALIDATED if passed else ExperimentState.REJECTED,
                                       actor=actor, reason=None if passed else "Evaluation gate failed")

    def _verify_model_row(self, row: sqlite3.Row) -> None:
        expected = row["artifact_sha256"]
        actual = self.sha256_file(row["artifact_path"])
        if actual != expected:
            raise RegistryError(f"Artifact integrity check failed for model {row['id']}.")

    def approve_promotion(self, model_id: str, *, approved_by: str, reason: str) -> None:
        if not approved_by.strip() or not reason.strip():
            raise RegistryError("Promotion approval requires a human approver and reason.")
        with self._connection() as conn:
            row = conn.execute("SELECT experiment_id, status FROM models WHERE id=?", (model_id,)).fetchone()
            if row is None or row["status"] != "validated":
                raise RegistryError("Only evaluated, validated candidates may be approved for promotion.")
            self._transition_with_conn(conn, row["experiment_id"], ExperimentState.PROMOTION_PENDING, actor=approved_by, reason=reason)
            self._audit(conn, "model", model_id, "evolution.promotion.approved", approved_by, {"reason": reason})

    def promote(self, model_id: str, *, actor: str) -> None:
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM models WHERE id=?", (model_id,)).fetchone()
            if row is None or row["status"] != "validated":
                raise RegistryError("Only validated candidates can be promoted.")
            exp = conn.execute("SELECT state FROM experiments WHERE id=?", (row["experiment_id"],)).fetchone()
            if exp is None or ExperimentState(exp["state"]) is not ExperimentState.PROMOTION_PENDING:
                raise RegistryError("Promotion requires recorded human approval.")
            self._verify_model_row(row)
            previous = conn.execute("SELECT id FROM models WHERE status='production' ORDER BY created_at DESC LIMIT 1").fetchone()
            conn.execute("UPDATE models SET status='archived' WHERE status='production'")
            conn.execute("UPDATE models SET status='production' WHERE id=?", (model_id,))
            conn.execute("INSERT INTO promotions(model_id, previous_model_id, approved_by, reason, created_at) VALUES (?, ?, ?, ?, ?)",
                         (model_id, previous["id"] if previous else None, actor, "Approved promotion", _now()))
            self._audit(conn, "model", model_id, "evolution.model.promoted", actor, {"previous_model_id": previous["id"] if previous else None})
            self._transition_with_conn(conn, row["experiment_id"], ExperimentState.PROMOTED, actor=actor)

    def rollback(self, model_id: str, *, actor: str, reason: str) -> None:
        if not reason.strip():
            raise RegistryError("Rollback requires a reason.")
        with self._connection() as conn:
            target = conn.execute("SELECT * FROM models WHERE id=?", (model_id,)).fetchone()
            if target is None or target["status"] == "rejected":
                raise RegistryError("Rollback target must be a registered non-rejected model.")
            self._verify_model_row(target)
            current = conn.execute("SELECT id FROM models WHERE status='production' LIMIT 1").fetchone()
            conn.execute("UPDATE models SET status='archived' WHERE status='production'")
            conn.execute("UPDATE models SET status='production' WHERE id=?", (model_id,))
            conn.execute("UPDATE promotions SET rolled_back_at=?, rollback_to_model_id=? WHERE model_id=? AND rolled_back_at IS NULL",
                         (_now(), model_id, current["id"] if current else ""))
            self._audit(conn, "model", model_id, "evolution.rollback.completed", actor, {"from_model_id": current["id"] if current else None, "reason": reason})

    def get_experiment(self, experiment_id: str) -> dict[str, Any] | None:
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM experiments WHERE id=?", (experiment_id,)).fetchone()
            return dict(row) if row else None

    def audit_trail(self, subject_id: str) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM audit_events WHERE subject_id=? ORDER BY id", (subject_id,)).fetchall()
            return [dict(row) for row in rows]

    def dashboard_snapshot(self) -> dict[str, Any]:
        """Verified registry state for UI/API consumers; never invents progress."""
        with self._connection() as conn:
            experiments = [dict(row) for row in conn.execute("SELECT id, name, state, base_model_id, dataset_id, updated_at, failure_reason FROM experiments ORDER BY updated_at DESC").fetchall()]
            models = [dict(row) for row in conn.execute("SELECT id, experiment_id, architecture, tokenizer_id, dataset_id, status, created_at, evaluation_json FROM models ORDER BY created_at DESC").fetchall()]
            production = next((model for model in models if model["status"] == "production"), None)
            return {"production_model": production, "experiments": experiments, "models": models,
                    "audit_events": [dict(row) for row in conn.execute("SELECT * FROM audit_events ORDER BY id DESC LIMIT 100").fetchall()]}
