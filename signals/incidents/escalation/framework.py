"""Escalation Framework.

Decides which downstream components should be made aware of a pain condition, and
dispatches notifications through whichever sinks have been registered. Sinks
are optional: when one is absent, the framework still produces an
EscalationRecord so escalation behavior stays transparent and auditable even
before the corresponding component has wired itself in.

The Escalation Framework escalates. It does not command -- sinks are notified,
never instructed.
"""

from __future__ import annotations

import dataclasses
from typing import Optional

from ..models import PainState
from ..types import EscalationTarget, PainStatus, Severity
from .records import EscalationRecord
from .sinks import BrainAwarenessSink, DiagnosticsSink, EndocrineInfluenceSink, HealthSupervisorPrioritySink


class EscalationFramework:
    def __init__(
        self,
        brain_sink: Optional[BrainAwarenessSink] = None,
        health_supervisor_sink: Optional[HealthSupervisorPrioritySink] = None,
        endocrine_sink: Optional[EndocrineInfluenceSink] = None,
        diagnostics_sink: Optional[DiagnosticsSink] = None,
    ):
        self._brain_sink = brain_sink
        self._health_supervisor_sink = health_supervisor_sink
        self._endocrine_sink = endocrine_sink
        self._diagnostics_sink = diagnostics_sink

    def evaluate_and_dispatch(self, state: PainState, *, is_chronic: bool = False) -> list[EscalationRecord]:
        targets = self._select_targets(state.severity, is_chronic)
        records: list[EscalationRecord] = []

        for target in targets:
            reason = self._reason_for(state.severity, is_chronic, target)
            record = EscalationRecord(
                pain_id=state.pain_id,
                target=target,
                severity_at_escalation=state.severity,
                reason=reason,
            )
            delivered = self._dispatch(target, state, reason, record)
            records.append(dataclasses.replace(record, delivered=delivered))

        if records:
            state.status = PainStatus.ESCALATED
            state.escalation_history.extend(records)

        return records

    def _select_targets(self, severity: Severity, is_chronic: bool) -> list[EscalationTarget]:
        targets: list[EscalationTarget] = [EscalationTarget.DIAGNOSTICS]
        if severity >= Severity.MODERATE:
            targets.append(EscalationTarget.BRAIN)
        if severity >= Severity.SEVERE:
            targets.append(EscalationTarget.HEART)
            targets.append(EscalationTarget.ENDOCRINE)
        if is_chronic and EscalationTarget.BRAIN not in targets:
            targets.append(EscalationTarget.BRAIN)
        return targets

    @staticmethod
    def _reason_for(severity: Severity, is_chronic: bool, target: EscalationTarget) -> str:
        if is_chronic and target == EscalationTarget.BRAIN:
            return "chronic unresolved distress"
        return f"severity reached {severity.name}"

    def _dispatch(self, target: EscalationTarget, state: PainState, reason: str, record: EscalationRecord) -> bool:
        snapshot = state.snapshot()
        if target == EscalationTarget.BRAIN and self._brain_sink is not None:
            self._brain_sink.notify_distress(snapshot, reason)
            return True
        if target == EscalationTarget.HEART and self._health_supervisor_sink is not None:
            self._health_supervisor_sink.notify_critical_strain(snapshot, reason)
            return True
        if target == EscalationTarget.ENDOCRINE and self._endocrine_sink is not None:
            self._endocrine_sink.request_regulatory_adjustment(snapshot, reason)
            return True
        if target == EscalationTarget.DIAGNOSTICS and self._diagnostics_sink is not None:
            self._diagnostics_sink.record_escalation(record)
            return True
        return False
