"""Priority Influence Layer.

Translates a pain condition's severity and persistence into an advisory urgency
recommendation. Other components -- chiefly the Brain and Reflex Engine -- may use this
to order attention. This layer never selects an action; it only influences how
loudly a condition competes for attention.
"""

from __future__ import annotations

from dataclasses import dataclass

from .models import PainState
from .types import Severity, UrgencyLevel


@dataclass(frozen=True)
class PriorityRecommendation:
    pain_id: str
    urgency: UrgencyLevel
    rationale: str
    severity: Severity


class PriorityInfluenceLayer:
    def recommend(self, state: PainState, *, is_chronic: bool = False) -> PriorityRecommendation:
        return PriorityRecommendation(
            pain_id=state.pain_id,
            urgency=self._urgency_for(state.severity, is_chronic),
            rationale=self._rationale_for(state.severity, is_chronic),
            severity=state.severity,
        )

    @staticmethod
    def _urgency_for(severity: Severity, is_chronic: bool) -> UrgencyLevel:
        if severity >= Severity.CRITICAL:
            return UrgencyLevel.IMMEDIATE
        if severity >= Severity.SEVERE:
            return UrgencyLevel.URGENT
        if severity >= Severity.MODERATE or is_chronic:
            return UrgencyLevel.ELEVATED
        return UrgencyLevel.ROUTINE

    @staticmethod
    def _rationale_for(severity: Severity, is_chronic: bool) -> str:
        if is_chronic:
            return f"unresolved at {severity.name} for an extended period"
        return f"severity classified as {severity.name}"
