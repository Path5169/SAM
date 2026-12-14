"""Scenario: Connection Degradation

    Respiratory Instability
        |
    Exchange Pain
        |
    Persistence Tracking
        |
    Escalation if Unresolved
"""

from __future__ import annotations

from datetime import timedelta

from signals.incidents import PainCategory, PainCore
from signals.incidents.escalation.framework import EscalationFramework
from signals.incidents.examples.mocks import MockBrain
from signals.incidents.integration import RespiratoryInstabilityPayload, evidence_from_respiratory_instability
from signals.incidents.persistence_tracker import PersistenceTracker


def run() -> None:
    brain = MockBrain()
    # A low chronic_occurrence_threshold lets the scenario demonstrate persistence
    # escalation without waiting on a real wall-clock duration.
    tracker = PersistenceTracker(chronic_duration=timedelta(hours=1), chronic_occurrence_threshold=3)
    core = PainCore(
        persistence_tracker=tracker,
        escalation_framework=EscalationFramework(brain_sink=brain),
    )
    core.lifecycle.initialize()
    core.lifecycle.activate()

    state = None
    for attempt in range(3):
        payload: RespiratoryInstabilityPayload = {
            "connection_id": "edge-link-7",
            "instability_score": 0.35,
            "description": "repeated connection instability",
        }
        evidence = evidence_from_respiratory_instability(payload)
        state = core.intake(PainCategory.EXCHANGE, evidence)

    assert state is not None
    print("=== Connection Degradation ===")
    print(f"occurrences: {state.occurrence_count}")
    print(f"severity: {state.severity.name}")
    print(f"escalated to brain: {len(brain.notifications) > 0}")


if __name__ == "__main__":
    run()
