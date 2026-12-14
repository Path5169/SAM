"""Scenario: HealthSupervisor detects sustained high workload.

HealthSupervisor (workload observation) -> trigger -> focus and alertness rise ->
mode shifts toward FOCUSED/HIGH_LOAD -> the Brain receives stronger focus
modulation. The Regulation module does not measure workload itself; it only
reacts to what the HealthSupervisor reports.
"""
from regulation import RegulationCore, TriggerEvent, TriggerSource


def run() -> None:
    core = RegulationCore()
    core.initialize()
    core.activate()

    core.submit_trigger(TriggerEvent(TriggerSource.HEART, "high_workload", magnitude=0.8))

    influence = None
    for _ in range(30):
        influence = core.tick()

    report = core.diagnostics_report()
    print(f"mode: {report.mode}")
    print(f"mode transitions: {[(t.from_mode.value, t.to_mode.value, t.tick) for t in report.mode_transitions_recent]}")
    print(f"focus_modulation (Brain): {influence.focus_modulation:.2f}")
    print(f"noise_tolerance (Sensory): {influence.noise_tolerance:.2f}")


if __name__ == "__main__":
    run()
