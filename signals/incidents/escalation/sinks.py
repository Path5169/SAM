"""Escalation sink interfaces.

Each Protocol here describes what another component would need to implement to
receive escalation from the Incident Signals. None of these components are implemented
in this package -- the Incident Signals only defines the contract it expects, and
defers the implementation to whoever owns that component.

All sinks receive an immutable PainStateSnapshot, never the live PainState, and
all of them are notified, never asked to act. The Incident Signals escalates; it does
not command.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from ..models import PainStateSnapshot

if TYPE_CHECKING:
    from .records import EscalationRecord


class BrainAwarenessSink(Protocol):
    """Implemented by the Brain. Receives conscious awareness of distress.

    The Incident Signals only informs; the Brain decides what, if anything, to do.
    """

    def notify_distress(self, snapshot: PainStateSnapshot, reason: str) -> None: ...


class HealthSupervisorPrioritySink(Protocol):
    """Implemented by the HealthSupervisor. Receives lifecycle-relevant strain so the HealthSupervisor
    can factor it into prioritization. The Incident Signals does not govern lifecycle.
    """

    def notify_critical_strain(self, snapshot: PainStateSnapshot, reason: str) -> None: ...


class EndocrineInfluenceSink(Protocol):
    """Implemented by the Regulation. Receives a request for regulatory
    adaptation. The Incident Signals never generates hormonal changes itself.
    """

    def request_regulatory_adjustment(self, snapshot: PainStateSnapshot, reason: str) -> None: ...


class DiagnosticsSink(Protocol):
    """Implemented by a diagnostics consumer. Receives the finished EscalationRecord
    for audit purposes, independent of whether PainCore's own diagnostics also logs it.
    """

    def record_escalation(self, record: "EscalationRecord") -> None: ...
