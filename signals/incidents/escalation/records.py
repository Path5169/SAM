"""Record of a single escalation dispatch, kept for diagnostics and audit trails."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from ..types import EscalationTarget, Severity


@dataclass(frozen=True)
class EscalationRecord:
    pain_id: str
    target: EscalationTarget
    severity_at_escalation: Severity
    reason: str
    dispatched_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    delivered: bool = False
