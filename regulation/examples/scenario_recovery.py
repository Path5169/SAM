"""Scenario: sustained high activity, then rest.

Repeated high-workload triggers simulate sustained activity. The
Equilibrium Manager detects the sustained elevation and dampens it, and
once triggers stop, natural decay plus equilibrium gradually restores
baseline operation without any external "calm down" signal.
"""
from regulation import RegulationCore, TriggerEvent, TriggerSource


def run() -> None:
    core = RegulationCore()
    core.initialize()
    core.activate()

    for _ in range(5):
        core.submit_trigger(TriggerEvent(TriggerSource.HEART, "high_workload", magnitude=0.9))
        for _ in range(10):
            core.tick()

    report = core.diagnostics_report()
    print(f"mode after sustained load: {report.mode}")
    print(f"equilibrium interventions so far: {len(report.equilibrium_records_recent)}")

    influence = None
    for _ in range(100):
        influence = core.tick()

    report = core.diagnostics_report()
    print(f"mode after rest: {report.mode}")
    print(f"focus_modulation after rest: {influence.focus_modulation:.2f}")


if __name__ == "__main__":
    run()
