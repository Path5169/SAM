"""Reinforcement Tracker.

Maintains the living record of reinforced patterns: which pattern_keys
have been reinforced, how strongly, how often, and how recently. Applies
diminishing returns so a single pattern cannot be reinforced without
bound (over-reinforcement), and defers to the RewardDecayEngine for any
time-based discounting.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Deque, Mapping
from uuid import UUID

from .decay import RewardDecayEngine
from .types import RewardSignal, utcnow


@dataclass(frozen=True, slots=True)
class ReinforcementEntry:
    pattern_key: str
    category_key: str
    score: float
    reinforcement_count: int
    first_reinforced_at: datetime
    last_reinforced_at: datetime
    recent_signal_ids: tuple[UUID, ...]


class ReinforcementTracker:
    """Tracks recurring beneficial outcomes per pattern_key."""

    def __init__(
        self,
        decay_engine: RewardDecayEngine,
        *,
        saturation_cap: float = 1.0,
        history_per_pattern: int = 20,
    ) -> None:
        if saturation_cap <= 0:
            raise ValueError("saturation_cap must be positive")
        self._decay_engine = decay_engine
        self._cap = saturation_cap
        self._history_limit = history_per_pattern
        self._entries: dict[str, ReinforcementEntry] = {}
        self._recent: dict[str, Deque[UUID]] = {}

    def reinforce(self, signal: RewardSignal) -> ReinforcementEntry:
        now = signal.created_at
        existing = self._entries.get(signal.pattern_key)
        recent = self._recent.setdefault(
            signal.pattern_key, deque(maxlen=self._history_limit)
        )
        recent.append(signal.id)
        contribution = signal.magnitude * signal.confidence

        if existing is None:
            entry = ReinforcementEntry(
                pattern_key=signal.pattern_key,
                category_key=signal.category_key,
                score=self._increment(0.0, contribution),
                reinforcement_count=1,
                first_reinforced_at=now,
                last_reinforced_at=now,
                recent_signal_ids=tuple(recent),
            )
        else:
            current = self.current_strength(signal.pattern_key, at=now)
            entry = replace(
                existing,
                score=self._increment(current, contribution),
                reinforcement_count=existing.reinforcement_count + 1,
                last_reinforced_at=now,
                recent_signal_ids=tuple(recent),
            )

        self._entries[signal.pattern_key] = entry
        return entry

    def current_strength(self, pattern_key: str, *, at: datetime | None = None) -> float:
        entry = self._entries.get(pattern_key)
        if entry is None:
            return 0.0
        moment = at or utcnow()
        elapsed = moment - entry.last_reinforced_at
        return self._decay_engine.decay(entry.score, elapsed, entry.category_key)

    def top_patterns(self, n: int = 10, *, at: datetime | None = None) -> list[tuple[str, float]]:
        moment = at or utcnow()
        strengths = [
            (key, self.current_strength(key, at=moment)) for key in self._entries
        ]
        strengths.sort(key=lambda pair: pair[1], reverse=True)
        return strengths[:n]

    def entry(self, pattern_key: str) -> ReinforcementEntry | None:
        return self._entries.get(pattern_key)

    def all_entries(self) -> Mapping[str, ReinforcementEntry]:
        return dict(self._entries)

    def restore(self, entries: list[ReinforcementEntry]) -> None:
        """Rehydrate tracker state, e.g. during lifecycle initialization."""
        for entry in entries:
            self._entries[entry.pattern_key] = entry
            self._recent[entry.pattern_key] = deque(
                entry.recent_signal_ids, maxlen=self._history_limit
            )

    def _increment(self, current: float, contribution: float) -> float:
        # Diminishing-returns saturation: the closer `current` is to the
        # cap, the less a new contribution adds. This is what prevents
        # over-reinforcement from many similar, repeated outcomes.
        headroom = max(self._cap - current, 0.0)
        return current + contribution * (headroom / self._cap)
