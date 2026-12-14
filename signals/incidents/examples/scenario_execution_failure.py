"""Scenario: Repeated Execution Failure

    Actuation
        |
    Repeated Failures
        |
    Pain Signal Generator
        |
    MODERATE Operational Pain
        |
    Brain Awareness
        |
    Diagnostics Updated
"""

from __future__ import annotations

from signals.incidents import PainCategory, PainCore, PainEvidence
from signals.incidents.escalation.framework import EscalationFramework
from signals.incidents.examples.mocks import MockBrain


def run() -> None:
    brain = MockBrain()
    core = PainCore(escalation_framework=EscalationFramework(brain_sink=brain))
    core.lifecycle.initialize()
    core.lifecycle.activate()

    state = None
    for _ in range(4):
        evidence = PainEvidence(
            source_component="muscular_system",
            description="repeated execution failure in task runner",
            raw_metric=0.55,
            fingerprint="muscular:task_runner:repeated_failure",
        )
        state = core.intake(PainCategory.OPERATIONAL, evidence)

    assert state is not None
    print("=== Repeated Execution Failure ===")
    print(f"severity: {state.severity.name}")
    print(f"brain notifications: {len(brain.notifications)}")
    print(f"diagnostics trend points: {len(core.diagnostics.severity_trend(state.pain_id))}")


if __name__ == "__main__":
    run()
