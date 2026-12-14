"""Pain Signal Generator.

Transforms raw PainEvidence into a PainSignal. This is a narrow, mechanical step:
it estimates a raw intensity from whatever quantification the evidence carries,
and otherwise preserves the evidence unchanged. It never assigns a Severity --
that belongs to the Severity Assessment Engine -- and it never decides whether
the condition matters; it only gives evidence a pain-shaped form.
"""

from __future__ import annotations

from .models import PainEvidence, PainSignal
from .types import PainCategory

# Evidence with no quantified metric still represents a real observation from
# another component -- it is treated as a weak-but-real signal rather than ignored.
_UNQUANTIFIED_BASE_INTENSITY = 0.3


class PainSignalGenerator:
    """Generates pain signals from evidence. Pain emerges from evidence, not assumptions."""

    def generate(self, category: PainCategory, evidence: PainEvidence) -> PainSignal:
        raw_intensity = self._estimate_raw_intensity(evidence)
        return PainSignal.create(category=category, evidence=evidence, raw_intensity=raw_intensity)

    @staticmethod
    def _estimate_raw_intensity(evidence: PainEvidence) -> float:
        if evidence.raw_metric is not None:
            return max(0.0, min(1.0, evidence.raw_metric))
        return _UNQUANTIFIED_BASE_INTENSITY
