"""Recovery Monitor.

Recognizes stabilization and winds a PainState's severity back down. The Recovery
Monitor never performs remediation -- it only reduces pain in response to evidence
that danger has decreased, and marks conditions resolved once severity reaches NONE.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from .models import PainEvidence, PainState
from .types import PainStatus, Severity

_DEFAULT_DECAY_STEP = 1


class RecoveryMonitor:
    """Reduces PainState severity in response to stabilizing evidence or idleness."""

    def __init__(self, decay_step: int = _DEFAULT_DECAY_STEP):
        self._decay_step = decay_step

    def observe_recovery(self, state: PainState, stabilizing_evidence: PainEvidence | None = None) -> PainState:
        """Apply one step of recovery to a PainState.

        `stabilizing_evidence` is accepted for provenance/context even though the
        current decay model is a fixed step -- future severity models may want to
        weigh the strength of the recovery evidence itself.
        """
        now = datetime.now(timezone.utc)
        if state.severity == Severity.NONE:
            state.status = PainStatus.RESOLVED
            state.resolved_at = state.resolved_at or now
            return state

        decayed_value = max(0, int(state.severity) - self._decay_step)
        state.severity = Severity(decayed_value)
        state.last_observed = now
        if state.severity == Severity.NONE:
            state.status = PainStatus.RESOLVED
            state.resolved_at = now
        else:
            state.status = PainStatus.RECOVERING
        return state

    def decay_idle_states(self, states: list[PainState], idle_after: timedelta) -> list[PainState]:
        """Apply recovery to states that have received no new evidence for a while.

        Intended to be called periodically (e.g. by a scheduler the Brain or HealthSupervisor
        drives) so that pain fades even when no explicit recovery evidence arrives.
        """
        now = datetime.now(timezone.utc)
        decayed: list[PainState] = []
        for state in states:
            if state.status == PainStatus.RESOLVED:
                continue
            if now - state.last_observed >= idle_after:
                decayed.append(self.observe_recovery(state))
        return decayed
