"""Hygiene Monitor.

Tracks application cleanliness over time: storage growth, waste
accumulation, resource fragmentation, archive growth, cleanup backlog,
and operational clutter. Produces a single hygiene score plus alerts
when thresholds are crossed.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from .types import HygieneAlert, HygieneRiskLevel, HygieneSnapshot

DEFAULT_WEIGHTS: dict[str, float] = {
    "waste_backlog": 0.30,
    "storage_growth": 0.20,
    "fragmentation": 0.20,
    "archive_growth": 0.10,
    "cleanup_backlog_age_hours": 0.20,
}

DEFAULT_THRESHOLDS: dict[HygieneRiskLevel, float] = {
    HygieneRiskLevel.HEALTHY: 80.0,
    HygieneRiskLevel.WATCH: 60.0,
    HygieneRiskLevel.ELEVATED: 40.0,
    HygieneRiskLevel.CRITICAL: 0.0,
}


@dataclass
class HygieneMonitor:
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    thresholds: dict[HygieneRiskLevel, float] = field(
        default_factory=lambda: dict(DEFAULT_THRESHOLDS)
    )
    _history: list[HygieneSnapshot] = field(default_factory=list, repr=False)
    _alerts: list[HygieneAlert] = field(default_factory=list, repr=False)

    def score(self, normalized_metrics: dict[str, float]) -> HygieneSnapshot:
        """normalized_metrics values are expected in [0.0, 1.0], where 0.0
        means no problem and 1.0 means maximally problematic.
        """
        penalty = sum(
            self.weights.get(name, 0.0) * min(max(value, 0.0), 1.0)
            for name, value in normalized_metrics.items()
        )
        total_weight = (
            sum(self.weights.get(name, 0.0) for name in normalized_metrics) or 1.0
        )
        score = max(0.0, 100.0 - (penalty / total_weight) * 100.0)
        risk = self._risk_for_score(score)

        snapshot = HygieneSnapshot(score=score, risk_level=risk, metrics=normalized_metrics)
        self._history.append(snapshot)

        if risk in (HygieneRiskLevel.ELEVATED, HygieneRiskLevel.CRITICAL):
            self._alerts.append(
                HygieneAlert(
                    alert_id=str(uuid.uuid4()),
                    risk_level=risk,
                    reason=f"hygiene score {score:.1f} fell into {risk.name}",
                )
            )

        return snapshot

    def _risk_for_score(self, score: float) -> HygieneRiskLevel:
        for level in (
            HygieneRiskLevel.HEALTHY,
            HygieneRiskLevel.WATCH,
            HygieneRiskLevel.ELEVATED,
        ):
            if score >= self.thresholds[level]:
                return level
        return HygieneRiskLevel.CRITICAL

    def trend(self, last_n: int = 10) -> list[HygieneSnapshot]:
        return self._history[-last_n:]

    def active_alerts(self) -> list[HygieneAlert]:
        return list(self._alerts)

    def clear_alerts(self) -> None:
        self._alerts.clear()
