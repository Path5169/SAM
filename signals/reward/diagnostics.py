"""Reward Diagnostics.

Read-only reporting over reinforcement state and signal history. Nothing
in this module mutates Reward state: diagnostics are purely
observational, built on top of the tracker, repository, and decay engine.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Mapping

from .categories import RewardCategoryRegistry
from .decay import RewardDecayEngine
from .persistence import RewardRepository
from .reinforcement import ReinforcementTracker
from .types import RewardSignal, utcnow


@dataclass(frozen=True, slots=True)
class CategoryStats:
    category_key: str
    label: str
    signal_count: int
    average_magnitude: float
    average_confidence: float


@dataclass(frozen=True, slots=True)
class TrendReport:
    pattern_key: str
    window: timedelta
    signal_count_in_window: int
    current_strength: float


@dataclass(frozen=True, slots=True)
class SuccessReport:
    total_signals: int
    total_patterns: int
    top_patterns: tuple[tuple[str, float], ...]
    category_breakdown: tuple[CategoryStats, ...]


class RewardDiagnostics:
    def __init__(
        self,
        tracker: ReinforcementTracker,
        repository: RewardRepository,
        decay_engine: RewardDecayEngine,
    ) -> None:
        self._tracker = tracker
        self._repository = repository
        self._decay_engine = decay_engine

    def history_for_pattern(self, pattern_key: str) -> list[RewardSignal]:
        return self._repository.load_signals(pattern_key)

    def reinforcement_trend(self, pattern_key: str, window: timedelta) -> TrendReport:
        now = utcnow()
        cutoff = now - window
        signals = [
            s for s in self._repository.load_signals(pattern_key)
            if s.created_at >= cutoff
        ]
        return TrendReport(
            pattern_key=pattern_key,
            window=window,
            signal_count_in_window=len(signals),
            current_strength=self._tracker.current_strength(pattern_key, at=now),
        )

    def distribution_by_category(self) -> Mapping[str, CategoryStats]:
        all_signals = self._repository.load_signals()
        buckets: dict[str, list[RewardSignal]] = {}
        for signal in all_signals:
            buckets.setdefault(signal.category_key, []).append(signal)

        stats: dict[str, CategoryStats] = {}
        for key, signals in buckets.items():
            count = len(signals)
            label = RewardCategoryRegistry.get(key).label if RewardCategoryRegistry.is_known(key) else key
            stats[key] = CategoryStats(
                category_key=key,
                label=label,
                signal_count=count,
                average_magnitude=sum(s.magnitude for s in signals) / count,
                average_confidence=sum(s.confidence for s in signals) / count,
            )
        return stats

    def decay_statistics(self) -> Mapping[str, float]:
        now = utcnow()
        return {
            pattern_key: self._tracker.current_strength(pattern_key, at=now)
            for pattern_key in self._tracker.all_entries()
        }

    def success_report(self) -> SuccessReport:
        all_signals = self._repository.load_signals()
        entries = self._tracker.all_entries()
        return SuccessReport(
            total_signals=len(all_signals),
            total_patterns=len(entries),
            top_patterns=tuple(self._tracker.top_patterns(10)),
            category_breakdown=tuple(self.distribution_by_category().values()),
        )
