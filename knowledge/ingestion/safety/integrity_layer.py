"""Validates intake before it enters the transformation pipeline.

This layer protects digestion itself -- it is not threat intelligence.
Anything it flags as a concern is escalated to the Threat Monitor through
the ThreatEscalationSink interface; the Ingestion does not decide
what the application-wide response should be.
"""
from dataclasses import dataclass
from ..intake.intake_models import RawIntake

_NULL_BYTE = "\x00"
_RECOGNIZED_FORMATS = {"text/plain", "text/markdown", "text/code", "text/records"}


@dataclass(frozen=True)
class IntegrityResult:
    is_valid: bool
    reason: str | None = None


class IntegrityValidator:
    def __init__(self, max_content_chars: int = 2_000_000):
        self._max_content_chars = max_content_chars

    def validate(self, raw_intake: RawIntake) -> IntegrityResult:
        if not raw_intake.content or not raw_intake.content.strip():
            return IntegrityResult(False, "empty_content")
        if _NULL_BYTE in raw_intake.content:
            return IntegrityResult(False, "binary_corruption_detected")
        if len(raw_intake.content) > self._max_content_chars:
            return IntegrityResult(False, "content_exceeds_size_boundary")
        if raw_intake.content_format not in _RECOGNIZED_FORMATS:
            return IntegrityResult(False, "unrecognized_content_format")
        return IntegrityResult(True, None)
