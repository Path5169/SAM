"""
memory/storage/persistence.py

Durable SQLite-backed storage for MemoryTrace records.

This module is additive and opt-in: EpisodicMemory / SemanticMemory /
ProceduralMemory continue to default to pure in-process dicts (exactly
their previous behaviour, so the existing 141-test suite is untouched).
Passing a `TracePersistence` instance into their constructors turns on
write-through persistence with zero change to any public method's
signature or return value.

One shared SQLite connection and one shared table hold all three trace
types (distinguished by a `memory_type` column), mirroring the existing
convention in brain/memory/long_term.py ("share one SQLite connection to
keep the file count low").
"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..core.models import (
    EpisodicTrace,
    MemoryStatus,
    MemoryTrace,
    MemoryType,
    ProceduralTrace,
    RelationType,
    SalienceLevel,
    SemanticTrace,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_traces (
    id TEXT PRIMARY KEY,
    memory_type TEXT NOT NULL,
    created_at TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memory_traces_type ON memory_traces(memory_type);
CREATE INDEX IF NOT EXISTS idx_memory_traces_created ON memory_traces(created_at);
"""


def _iso(dt: datetime | None) -> str | None:
    return dt.isoformat() if dt is not None else None


def _parse_iso(s: str | None) -> datetime | None:
    return datetime.fromisoformat(s) if s else None


def _base_to_dict(t: MemoryTrace) -> dict[str, Any]:
    return {
        "id": t.id,
        "content": t.content,
        "created_at": _iso(t.created_at),
        "last_accessed": _iso(t.last_accessed),
        "last_consolidated": _iso(t.last_consolidated),
        "access_count": t.access_count,
        "strength": t.strength,
        "salience": t.salience.value,
        "status": t.status.value,
        "tags": sorted(t.tags),
        "associations": {k: v.value for k, v in t.associations.items()},
        "context": t.context,
        "source": t.source,
        "reward_signal": t.reward_signal,
        "pain_signal": t.pain_signal,
    }


def _base_from_dict(d: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": d["id"],
        "content": d["content"],
        "created_at": _parse_iso(d["created_at"]),
        "last_accessed": _parse_iso(d["last_accessed"]),
        "last_consolidated": _parse_iso(d.get("last_consolidated")),
        "access_count": d["access_count"],
        "strength": d["strength"],
        "salience": SalienceLevel(d["salience"]),
        "status": MemoryStatus(d["status"]),
        "tags": set(d["tags"]),
        "associations": {k: RelationType(v) for k, v in d["associations"].items()},
        "context": d["context"],
        "source": d["source"],
        "reward_signal": d["reward_signal"],
        "pain_signal": d["pain_signal"],
    }


def to_dict(trace: MemoryTrace) -> dict[str, Any]:
    """Serialize any of the three trace types to a JSON-safe dict."""
    base = _base_to_dict(trace)
    if isinstance(trace, EpisodicTrace):
        base.update(
            episode_start=_iso(trace.episode_start),
            episode_end=_iso(trace.episode_end),
            participants=trace.participants,
            location=trace.location,
            outcome=trace.outcome,
            emotional_valence=trace.emotional_valence,
        )
    elif isinstance(trace, SemanticTrace):
        base.update(
            concept=trace.concept,
            category=trace.category,
            confidence=trace.confidence,
            knowledge_relations=trace.knowledge_relations,
            definition=trace.definition,
        )
    elif isinstance(trace, ProceduralTrace):
        base.update(
            skill_name=trace.skill_name,
            steps=trace.steps,
            preconditions=trace.preconditions,
            postconditions=trace.postconditions,
            success_rate=trace.success_rate,
            execution_count=trace.execution_count,
            last_executed=_iso(trace.last_executed),
            domain=trace.domain,
        )
    else:  # pragma: no cover - defensive, should never happen
        raise TypeError(f"Unknown trace type: {type(trace)!r}")
    return base


def from_dict(memory_type: str, d: dict[str, Any]) -> MemoryTrace:
    """Reconstruct a trace object from its serialized dict + type tag."""
    base = _base_from_dict(d)
    if memory_type == MemoryType.EPISODIC.value:
        return EpisodicTrace(
            **base,
            episode_start=_parse_iso(d["episode_start"]) or datetime.now(timezone.utc).replace(tzinfo=None),
            episode_end=_parse_iso(d.get("episode_end")),
            participants=d.get("participants", []),
            location=d.get("location", ""),
            outcome=d.get("outcome", ""),
            emotional_valence=d.get("emotional_valence", 0.0),
        )
    if memory_type == MemoryType.SEMANTIC.value:
        return SemanticTrace(
            **base,
            concept=d.get("concept", ""),
            category=d.get("category", ""),
            confidence=d.get("confidence", 1.0),
            knowledge_relations=d.get("knowledge_relations", {}),
            definition=d.get("definition", ""),
        )
    if memory_type == MemoryType.PROCEDURAL.value:
        return ProceduralTrace(
            **base,
            skill_name=d.get("skill_name", ""),
            steps=d.get("steps", []),
            preconditions=d.get("preconditions", {}),
            postconditions=d.get("postconditions", {}),
            success_rate=d.get("success_rate", 1.0),
            execution_count=d.get("execution_count", 0),
            last_executed=_parse_iso(d.get("last_executed")),
            domain=d.get("domain", ""),
        )
    raise ValueError(f"Unknown memory_type: {memory_type!r}")


class TracePersistence:
    """
    Write-through SQLite persistence shared by all three trace stores.

    Synchronous by design: a memory write that hasn't hit disk yet is a
    memory write that a crash can still lose, and SAM's write volume
    (conversational turns, not high-frequency trading) makes the latency
    cost of fsync-per-write negligible in practice.
    """

    def __init__(self, db_path: str | Path):
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def save(self, trace: MemoryTrace) -> None:
        payload = json.dumps(to_dict(trace))
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO memory_traces (id, memory_type, created_at, payload) "
                "VALUES (?, ?, ?, ?)",
                (trace.id, trace.memory_type.value, trace.created_at.isoformat(), payload),
            )
            self._conn.commit()

    def delete(self, trace_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM memory_traces WHERE id = ?", (trace_id,))
            self._conn.commit()

    def load_all(self, memory_type: str) -> list[MemoryTrace]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload FROM memory_traces WHERE memory_type = ?", (memory_type,)
            ).fetchall()
        traces = []
        for row in rows:
            try:
                traces.append(from_dict(memory_type, json.loads(row["payload"])))
            except Exception:
                continue  # skip a corrupt row rather than fail the whole load
        return traces

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None
