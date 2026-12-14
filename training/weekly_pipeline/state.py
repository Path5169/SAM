"""
training/weekly_pipeline/state.py

Tiny persisted state so the weekly pipeline:
  (a) knows whether it's currently enabled ("can be stopped too ofc"),
  (b) doesn't double-run if checked more than once on the same Sunday,
  (c) has an audit trail of what happened on past runs.

Deliberately just a JSON file, not a database -- this only gets written
to ~once a day at most (or manually via stop/start).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional


@dataclass(slots=True)
class PipelineState:
    enabled: bool = True
    last_run_started: Optional[str] = None      # ISO 8601, tz-aware
    last_run_completed: Optional[str] = None     # ISO 8601, tz-aware
    last_run_status: Optional[str] = None        # "success" | "failed" | "skipped_regression"
    last_run_week_id: Optional[str] = None       # e.g. "2026-W36"
    history: list[dict] = field(default_factory=list)  # append-only, most recent last


def load_state(path: Path) -> PipelineState:
    if not path.exists():
        return PipelineState()
    raw = json.loads(path.read_text())
    return PipelineState(**raw)


def save_state(path: Path, state: PipelineState) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(state), indent=2, default=str))


def record_run_start(path: Path, state: PipelineState, week_id: str, when: datetime) -> PipelineState:
    state.last_run_started = when.isoformat()
    state.last_run_week_id = week_id
    save_state(path, state)
    return state


def record_run_end(path: Path, state: PipelineState, when: datetime, status: str, detail: str = "") -> PipelineState:
    state.last_run_completed = when.isoformat()
    state.last_run_status = status
    state.history.append({
        "week_id": state.last_run_week_id,
        "completed": state.last_run_completed,
        "status": status,
        "detail": detail,
    })
    save_state(path, state)
    return state


def stop(path: Path) -> PipelineState:
    """Disable the pipeline. It will not auto-run again until start() is called."""
    state = load_state(path)
    state.enabled = False
    save_state(path, state)
    return state


def start(path: Path) -> PipelineState:
    """Re-enable the pipeline."""
    state = load_state(path)
    state.enabled = True
    save_state(path, state)
    return state
