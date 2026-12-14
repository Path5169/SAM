"""Pain Core.

The central coordinator of pain processing. Aggregates incoming evidence,
maintains active pain states, and coordinates the Signal Generator, Severity
Assessment Engine, Persistence Tracker, Recovery Monitor, Escalation Framework,
Priority Influence Layer, Diagnostics, and Lifecycle.

The Pain Core signals. It does not govern -- it never chooses what SAM should
do about a pain condition; that remains the Brain's responsibility.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional

from .diagnostics import PainDiagnostics
from .escalation.framework import EscalationFramework
from .lifecycle import PainSystemLifecycle
from .models import PainEvidence, PainOccurrence, PainState
from .persistence_tracker import PersistenceTracker
from .priority import PriorityInfluenceLayer, PriorityRecommendation
from .recovery_monitor import RecoveryMonitor
from .severity_engine import SeverityAssessmentEngine
from .signal_generator import PainSignalGenerator
from .types import PainCategory, PainStatus


class PainCore:
    def __init__(
        self,
        signal_generator: Optional[PainSignalGenerator] = None,
        severity_engine: Optional[SeverityAssessmentEngine] = None,
        persistence_tracker: Optional[PersistenceTracker] = None,
        recovery_monitor: Optional[RecoveryMonitor] = None,
        escalation_framework: Optional[EscalationFramework] = None,
        priority_layer: Optional[PriorityInfluenceLayer] = None,
        diagnostics: Optional[PainDiagnostics] = None,
        lifecycle: Optional[PainSystemLifecycle] = None,
    ):
        self._signal_generator = signal_generator or PainSignalGenerator()
        self._severity_engine = severity_engine or SeverityAssessmentEngine()
        self._persistence_tracker = persistence_tracker or PersistenceTracker()
        self._recovery_monitor = recovery_monitor or RecoveryMonitor()
        self._escalation_framework = escalation_framework or EscalationFramework()
        self._priority_layer = priority_layer or PriorityInfluenceLayer()
        self.diagnostics = diagnostics or PainDiagnostics()
        self.lifecycle = lifecycle or PainSystemLifecycle()

        self._states: dict[str, PainState] = {}

    def intake(self, category: PainCategory, evidence: PainEvidence) -> Optional[PainState]:
        """Report evidence of damage, strain, instability, or risk.

        Returns the updated PainState, or None if the Incident Signals is not
        currently accepting intake (e.g. it has been shut down).
        """
        if not self.lifecycle.accepts_intake():
            return None

        signal = self._signal_generator.generate(category, evidence)
        pain_id = evidence.resolved_fingerprint(category)

        state = self._states.get(pain_id)
        if state is None:
            state = PainState(pain_id=pain_id, category=category, source_component=evidence.source_component)
            self._states[pain_id] = state

        assessment = self._severity_engine.assess(signal, state.occurrences)
        state.occurrences.append(PainOccurrence(signal=signal, assessment=assessment))
        state.occurrence_count += 1
        state.last_observed = signal.created_at
        state.severity = max(state.severity, assessment.severity)
        state.status = PainStatus.ACTIVE

        now = datetime.now(timezone.utc)
        persistence_verdict = self._persistence_tracker.evaluate(state, now)
        if persistence_verdict.should_escalate_severity:
            state.severity = persistence_verdict.escalated_severity

        self.diagnostics.record_state(state)

        if self.lifecycle.accepts_escalation():
            records = self._escalation_framework.evaluate_and_dispatch(
                state, is_chronic=persistence_verdict.is_chronic
            )
            for record in records:
                self.diagnostics.record_escalation(record)

        return state

    def report_recovery(
        self, pain_id: str, stabilizing_evidence: Optional[PainEvidence] = None
    ) -> Optional[PainState]:
        """Report evidence that danger for a tracked condition has decreased."""
        state = self._states.get(pain_id)
        if state is None:
            return None
        self._recovery_monitor.observe_recovery(state, stabilizing_evidence)
        self.diagnostics.record_state(state)
        return state

    def decay_idle_states(self, idle_after: timedelta) -> list[PainState]:
        """Allow pain to fade for conditions that have received no new evidence
        for at least `idle_after`. Intended to be invoked periodically."""
        decayed = self._recovery_monitor.decay_idle_states(self.active_states(), idle_after)
        for state in decayed:
            self.diagnostics.record_state(state)
        return decayed

    def priority_for(self, pain_id: str) -> Optional[PriorityRecommendation]:
        state = self._states.get(pain_id)
        if state is None:
            return None
        verdict = self._persistence_tracker.evaluate(state, datetime.now(timezone.utc))
        return self._priority_layer.recommend(state, is_chronic=verdict.is_chronic)

    def get_state(self, pain_id: str) -> Optional[PainState]:
        return self._states.get(pain_id)

    def active_states(self) -> list[PainState]:
        return [s for s in self._states.values() if s.status != PainStatus.RESOLVED]

    def all_states(self) -> list[PainState]:
        return list(self._states.values())
