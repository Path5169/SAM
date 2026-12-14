"""Python port of threat_monitor/patterns/{Baseline,PatternAwareness}.ts."""

from __future__ import annotations

import math
import time
from typing import Optional

from .types import BaselineDeviation, BaselinePattern, Observation

_MIN_SAMPLES = 10   # Don't trust deviation checks until we have enough samples.
_MAX_SAMPLES = 200  # Cap the sliding window.
_SIGMA_THRESHOLD = 2.5


class Baseline:
    """Maintains a rolling statistical model (mean + stddev) for
    numeric metrics emitted by each component.

    Deviation is reported in sigma-units so callers can apply their
    own sensitivity thresholds without touching this class.
    """

    def __init__(self) -> None:
        self._patterns: dict[str, BaselinePattern] = {}

    @staticmethod
    def _key(component_id: str, metric: str) -> str:
        return f"{component_id}::{metric}"

    def record(self, component_id: str, metric: str, value: float) -> None:
        k = self._key(component_id, metric)
        prior = self._patterns.get(k)
        samples = (prior.samples[-(_MAX_SAMPLES - 1):] + [value]) if prior else [value]

        mean = sum(samples) / len(samples)
        variance = sum((s - mean) ** 2 for s in samples) / len(samples)

        self._patterns[k] = BaselinePattern(
            component_id=component_id,
            metric=metric,
            samples=samples,
            mean=mean,
            std_dev=math.sqrt(variance),
            updated_at=time.time() * 1000.0,
        )

    def is_established(self, component_id: str, metric: str) -> bool:
        p = self._patterns.get(self._key(component_id, metric))
        return p is not None and len(p.samples) >= _MIN_SAMPLES

    def check_deviation(self, component_id: str, metric: str, value: float) -> Optional[BaselineDeviation]:
        """Returns a BaselineDeviation if the value exceeds
        _SIGMA_THRESHOLD, None if it is within normal range or the
        baseline is not yet established."""
        p = self._patterns.get(self._key(component_id, metric))
        if p is None or len(p.samples) < _MIN_SAMPLES:
            return None

        if p.std_dev == 0:
            sigma = 0.0 if value == p.mean else math.inf
        else:
            sigma = abs(value - p.mean) / p.std_dev

        if sigma < _SIGMA_THRESHOLD:
            return None

        return BaselineDeviation(
            component_id=component_id,
            metric=metric,
            expected_range=(
                p.mean - _SIGMA_THRESHOLD * p.std_dev,
                p.mean + _SIGMA_THRESHOLD * p.std_dev,
            ),
            observed=value,
            sigma_distance=sigma,
        )

    def get_pattern(self, component_id: str, metric: str) -> Optional[BaselinePattern]:
        return self._patterns.get(self._key(component_id, metric))

    def all(self) -> list[BaselinePattern]:
        return list(self._patterns.values())


_KNOWN_METRICS = (
    "durationMs",
    "latencyMs",
    "failureCount",
    "errorRate",
    "messageCount",
    "retryCount",
    "queueDepth",
    "throughput",
)


class PatternAwareness:
    """Bridges raw observations and the statistical Baseline.

    Extracts numeric metrics from observation payloads, feeds them to
    the Baseline, and surfaces deviations for the rest of the system.

    The goal is understanding normality -- not prediction.
    """

    def __init__(self) -> None:
        self._baseline = Baseline()

    def observe(self, observation: Observation) -> list[BaselineDeviation]:
        """Record an observation and return any baseline deviations
        found. An empty list means the observation was within normal
        range."""
        metrics = self._extract_metrics(observation)
        deviations: list[BaselineDeviation] = []

        for metric, value in metrics.items():
            self._baseline.record(observation.source.id, metric, value)
            deviation = self._baseline.check_deviation(observation.source.id, metric, value)
            if deviation is not None:
                deviations.append(deviation)

        return deviations

    def get_baseline(self) -> Baseline:
        return self._baseline

    @staticmethod
    def _extract_metrics(obs: Observation) -> dict[str, float]:
        candidates = obs.payload
        numeric: dict[str, float] = {}
        for key in _KNOWN_METRICS:
            value = candidates.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                numeric[key] = value
        return numeric
