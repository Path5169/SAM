"""Runs every example scenario in sequence. Useful as a smoke test and as a
human-readable demonstration of how the Incident Signals behaves end to end."""

from __future__ import annotations

from signals.incidents.examples import (
    scenario_chronic_distress,
    scenario_connection_degradation,
    scenario_execution_failure,
    scenario_threat_escalation,
    scenario_recovery,
)


def run_all() -> None:
    scenario_execution_failure.run()
    print()
    scenario_threat_escalation.run()
    print()
    scenario_connection_degradation.run()
    print()
    scenario_recovery.run()
    print()
    scenario_chronic_distress.run()


if __name__ == "__main__":
    run_all()
