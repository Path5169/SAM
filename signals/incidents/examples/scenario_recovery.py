"""Scenario: Recovery

    Danger Reduced
        |
    Recovery Monitor
        |
    Pain Intensity Decreases
        |
    Resolution Recorded
"""

from __future__ import annotations

from signals.incidents import PainCategory, PainCore, PainEvidence


def run() -> None:
    core = PainCore()
    core.lifecycle.initialize()
    core.lifecycle.activate()

    evidence = PainEvidence(
        source_component="muscular_system",
        description="sustained execution strain",
        raw_metric=0.8,
        fingerprint="muscular:batch_job:strain",
    )
    state = core.intake(PainCategory.RESOURCE, evidence)
    assert state is not None
    print("=== Recovery ===")
    print(f"initial severity: {state.severity.name}")

    while state.status.value != "resolved":
        state = core.report_recovery(state.pain_id)

    print(f"final severity: {state.severity.name}")
    print(f"status: {state.status.name}")
    print(f"resolved_at recorded: {state.resolved_at is not None}")


if __name__ == "__main__":
    run()
