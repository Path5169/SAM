"""Trust Evaluation Layer: scores and tracks how much exposure risk a given
source represents.

It informs Access Control and Exposure decisions but does not itself decide
what should happen as a result: that line belongs to the Brain, not the
Security module.
"""

from __future__ import annotations

import time

from security.models import TrustLevel, TrustRecord

_SCORE_THRESHOLDS: list[tuple[float, TrustLevel]] = [
    (0.9, TrustLevel.TRUSTED),
    (0.7, TrustLevel.VERIFIED),
    (0.4, TrustLevel.LIMITED),
    (0.15, TrustLevel.RESTRICTED),
    (float("-inf"), TrustLevel.BLOCKED),
]

_SUCCESS_DELTA = 0.03
_DENIAL_DELTA = -0.05
_VIOLATION_DELTA = -0.25
_MIN_SCORE = 0.0
_MAX_SCORE = 1.0
_DEFAULT_SCORE = 0.3  # unverified sources start leaning RESTRICTED


def _level_for_score(score: float) -> TrustLevel:
    for threshold, level in _SCORE_THRESHOLDS:
        if score >= threshold:
            return level
    return TrustLevel.BLOCKED


class TrustEvaluationLayer:
    def __init__(self) -> None:
        self._records: dict[str, TrustRecord] = {}

    def _record_for(self, source_id: str) -> TrustRecord:
        record = self._records.get(source_id)
        if record is None:
            record = TrustRecord(source_id=source_id, score=_DEFAULT_SCORE, level=_level_for_score(_DEFAULT_SCORE))
            self._records[source_id] = record
        return record

    def evaluate(self, source_id: str) -> TrustLevel:
        return self._record_for(source_id).level

    def record_success(self, source_id: str) -> TrustRecord:
        return self._adjust(source_id, _SUCCESS_DELTA, successful=True)

    def record_denial(self, source_id: str) -> TrustRecord:
        return self._adjust(source_id, _DENIAL_DELTA, denied=True)

    def record_violation(self, source_id: str) -> TrustRecord:
        return self._adjust(source_id, _VIOLATION_DELTA, violated=True)

    def _adjust(
        self,
        source_id: str,
        delta: float,
        *,
        successful: bool = False,
        denied: bool = False,
        violated: bool = False,
    ) -> TrustRecord:
        record = self._record_for(source_id)
        record.score = min(_MAX_SCORE, max(_MIN_SCORE, record.score + delta))
        record.level = _level_for_score(record.score)
        record.successful_interactions += int(successful)
        record.denied_interactions += int(denied)
        record.violations += int(violated)
        record.last_updated = time.time()
        return record

    def set_trust(self, source_id: str, level: TrustLevel, score: float | None = None) -> TrustRecord:
        """Explicit override for when an external authority (e.g. a future
        identity/verification component) has already established trust."""
        record = self._record_for(source_id)
        record.level = level
        if score is not None:
            record.score = score
        record.last_updated = time.time()
        return record

    def record_for(self, source_id: str) -> TrustRecord | None:
        return self._records.get(source_id)

    def all_records(self) -> list[TrustRecord]:
        return list(self._records.values())

    def stale_records(self, older_than_seconds: float) -> list[str]:
        cutoff = time.time() - older_than_seconds
        return [r.source_id for r in self._records.values() if r.last_updated < cutoff]

    def purge(self, source_ids: list[str]) -> None:
        for source_id in source_ids:
            self._records.pop(source_id, None)
