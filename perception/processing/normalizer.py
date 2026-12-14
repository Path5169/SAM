from __future__ import annotations

import time

from ..models.perception_signal import PerceptionSignal
from ..models.perception_event import PerceptionEvent, SenseType, ReflexPriority

# Signal types that require immediate Reflex Engine notification.
_REFLEX_SIGNAL_TYPES: frozenset[str] = frozenset({
    "critical_error",
    "hardware_failure",
    "emergency_input",
    "security_breach",
})

# Maps module IDs to their SenseType.
_SENSE_TYPE_MAP: dict[str, SenseType] = {
    "vision":            SenseType.VISION,
    "auditory":          SenseType.AUDITORY,
    "system_awareness":  SenseType.SYSTEM_AWARENESS,
    "input_awareness":   SenseType.INPUT_AWARENESS,
}


class Normalizer:
    """
    Converts raw SensorySignals into structured PerceptionEvents.

    Responsibilities:
    - Standardize payload format.
    - Attach timestamps and source metadata.
    - Identify SenseType from source module.
    - Assess reflex priority.

    The Normalizer does not interpret the payload content.
    It structures perception: it does not assign meaning.
    """

    def normalize(self, signal: PerceptionSignal) -> PerceptionEvent:
        return PerceptionEvent.create(
            sense_type=_SENSE_TYPE_MAP.get(signal.source_module, SenseType.UNKNOWN),
            signal_type=signal.signal_type,
            payload=self._extract_payload(signal),
            source_module=signal.source_module,
            reflex_priority=self._assess_reflex_priority(signal),
            metadata={
                "capture_latency_ms": round(
                    (time.monotonic() - signal.captured_at) * 1000, 3
                ),
                **signal.metadata,
            },
        )

    def _extract_payload(self, signal: PerceptionSignal) -> dict:
        raw = signal.raw_data
        if isinstance(raw, dict):
            return raw
        # Non-dict payloads are wrapped for uniform downstream access.
        return {"data": raw}

    def _assess_reflex_priority(self, signal: PerceptionSignal) -> ReflexPriority:
        if signal.signal_type in _REFLEX_SIGNAL_TYPES:
            return ReflexPriority.CRITICAL
        return ReflexPriority.NONE
