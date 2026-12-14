"""Scenario: Chronic Distress

    Persistent Moderate Pain
        |
    Persistence Tracker
        |
    Escalation Threshold Reached
        |
    Brain Awareness Increased
"""

from __future__ import annotations

from datetime import timedelta

from signals.incidents import PainCategory, PainCore, PainEvidence
from signals.incidents.escalation.framework import EscalationFramework
from signals.incidents.examples.mocks import MockBrain
from signals.incidents.persistence_tracker import PersistenceTracker


def run() -> None:
    brain = MockBrain()
    tracker = PersistenceTracker(chronic_duration=timedelta(hours=1), chronic_occurrence_threshold=5)
    core = PainCore(
        persistence_tracker=tracker,
        escalation_framework=EscalationFramework(brain_sink=brain),
    )
    core.lifecycle.initialize()
    core.lifecycle.activate()

    state = None
    for _ in range(5):
        evidence = PainEvidence(
            source_component="ingestion",
            description="prolonged informational strain processing large corpus",
            raw_metric=0.45,
            fingerprint="digestive:corpus_ingest:strain",
        )
        state = core.intake(PainCategory.OPERATIONAL, evidence)

    assert state is not None
    priority = core.priority_for(state.pain_id)
    print("=== Chronic Distress ===")
    print(f"occurrences: {state.occurrence_count}")
    print(f"severity: {state.severity.name}")
    print(f"urgency: {priority.urgency.name if priority else 'n/a'}")
    print(f"brain notifications: {len(brain.notifications)}")


if __name__ == "__main__":
    run()
