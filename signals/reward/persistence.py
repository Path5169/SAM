"""Reward persistence.

Defines the storage contract (RewardRepository) plus two concrete
implementations: an in-memory store (default, always available, no
dependencies) and a JSON file store (durable, still dependency-free).
SAM's application may later inject a different repository implementation
without any other Reward module needing to change.
"""
from __future__ import annotations

import json
import threading
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Protocol, runtime_checkable
from uuid import UUID

from .reinforcement import ReinforcementEntry
from .types import Provenance, RewardLevel, RewardSignal, SourceComponent


@runtime_checkable
class RewardRepository(Protocol):
    def save_signal(self, signal: RewardSignal) -> None: ...
    def load_signals(self, pattern_key: str | None = None) -> list[RewardSignal]: ...
    def save_entries(self, entries: list[ReinforcementEntry]) -> None: ...
    def load_entries(self) -> list[ReinforcementEntry]: ...


class InMemoryRewardRepository:
    """Default, dependency-free repository. State is lost on process restart."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._signals: list[RewardSignal] = []
        self._entries: dict[str, ReinforcementEntry] = {}

    def save_signal(self, signal: RewardSignal) -> None:
        with self._lock:
            self._signals.append(signal)

    def load_signals(self, pattern_key: str | None = None) -> list[RewardSignal]:
        with self._lock:
            if pattern_key is None:
                return list(self._signals)
            return [s for s in self._signals if s.pattern_key == pattern_key]

    def save_entries(self, entries: list[ReinforcementEntry]) -> None:
        with self._lock:
            for entry in entries:
                self._entries[entry.pattern_key] = entry

    def load_entries(self) -> list[ReinforcementEntry]:
        with self._lock:
            return list(self._entries.values())


class JSONFileRewardRepository:
    """Durable repository backed by two flat JSON files on disk."""

    def __init__(self, directory: Path | str) -> None:
        self._dir = Path(directory)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._signals_path = self._dir / "signals.json"
        self._entries_path = self._dir / "entries.json"
        self._lock = threading.Lock()

    def save_signal(self, signal: RewardSignal) -> None:
        with self._lock:
            signals = self._read(self._signals_path)
            signals.append(_signal_to_dict(signal))
            self._write(self._signals_path, signals)

    def load_signals(self, pattern_key: str | None = None) -> list[RewardSignal]:
        with self._lock:
            raw = self._read(self._signals_path)
        signals = [_signal_from_dict(d) for d in raw]
        if pattern_key is None:
            return signals
        return [s for s in signals if s.pattern_key == pattern_key]

    def save_entries(self, entries: list[ReinforcementEntry]) -> None:
        with self._lock:
            existing = {e["pattern_key"]: e for e in self._read(self._entries_path)}
            for entry in entries:
                existing[entry.pattern_key] = _entry_to_dict(entry)
            self._write(self._entries_path, list(existing.values()))

    def load_entries(self) -> list[ReinforcementEntry]:
        with self._lock:
            raw = self._read(self._entries_path)
        return [_entry_from_dict(d) for d in raw]

    @staticmethod
    def _read(path: Path) -> list[dict]:
        if not path.exists():
            return []
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    @staticmethod
    def _write(path: Path, data: list[dict]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, default=str)


def _signal_to_dict(signal: RewardSignal) -> dict:
    d = asdict(signal)
    d["id"] = str(signal.id)
    d["created_at"] = signal.created_at.isoformat()
    d["provenance"]["observed_at"] = signal.provenance.observed_at.isoformat()
    d["provenance"]["source_component"] = str(signal.provenance.source_component)
    d["level"] = int(signal.level)
    return d


def _signal_from_dict(d: dict) -> RewardSignal:
    provenance = Provenance(
        source_component=SourceComponent(d["provenance"]["source_component"]),
        originating_event=d["provenance"]["originating_event"],
        observed_at=datetime.fromisoformat(d["provenance"]["observed_at"]),
        evidence=d["provenance"]["evidence"],
    )
    return RewardSignal(
        id=UUID(d["id"]),
        category_key=d["category_key"],
        level=RewardLevel(d["level"]),
        magnitude=d["magnitude"],
        confidence=d["confidence"],
        pattern_key=d["pattern_key"],
        provenance=provenance,
        created_at=datetime.fromisoformat(d["created_at"]),
    )


def _entry_to_dict(entry: ReinforcementEntry) -> dict:
    d = asdict(entry)
    d["first_reinforced_at"] = entry.first_reinforced_at.isoformat()
    d["last_reinforced_at"] = entry.last_reinforced_at.isoformat()
    d["recent_signal_ids"] = [str(i) for i in entry.recent_signal_ids]
    return d


def _entry_from_dict(d: dict) -> ReinforcementEntry:
    return ReinforcementEntry(
        pattern_key=d["pattern_key"],
        category_key=d["category_key"],
        score=d["score"],
        reinforcement_count=d["reinforcement_count"],
        first_reinforced_at=datetime.fromisoformat(d["first_reinforced_at"]),
        last_reinforced_at=datetime.fromisoformat(d["last_reinforced_at"]),
        recent_signal_ids=tuple(UUID(i) for i in d["recent_signal_ids"]),
    )
