"""Integration interfaces.

PainIntakePort is the one contract other components use to report evidence to the
Incident Signals. Everything below it (signal generation, severity assessment,
escalation...) is an implementation detail of PainCore.

The Future* protocols are placeholders for components that do not exist yet (Reward
System, Self Model). They are defined so those components can be wired in later
without forcing a redesign of the Incident Signals -- but nothing here implements them.
"""

from __future__ import annotations

from typing import Protocol

from .models import PainEvidence, PainState
from .types import PainCategory, Severity


class PainIntakePort(Protocol):
    """Ingestion contract for reporting evidence of damage, strain, instability,
    or risk. PainCore.intake() is the concrete implementation."""

    def intake(self, category: PainCategory, evidence: PainEvidence) -> PainState | None: ...


class FutureSelfModelDistressView(Protocol):
    """Placeholder for an eventual Self Model component that may want a continuous read
    of application distress to maintain self-awareness. Not implemented in this package.
    """

    def current_distress_level(self) -> Severity: ...


class FutureRewardSystemContrastPort(Protocol):
    """Placeholder for an eventual Reward that may want to contrast positive
    reinforcement against active pain to avoid sending the application conflicting
    signals. Not implemented in this package.
    """

    def active_pain_summary(self) -> dict[str, int]: ...
