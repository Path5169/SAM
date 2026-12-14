"""Scenario: Brain requests exploration.

Brain (deliberate decision to explore) -> trigger -> exploration signal
rises -> novelty tolerance follows via exploration_modulation -> mode
transitions to EXPLORATORY smoothly, without any hard-coded mode switch.
"""
from regulation import RegulationCore, TriggerEvent, TriggerSource


def run() -> None:
    core = RegulationCore()
    core.initialize()
    core.activate()

    core.submit_trigger(TriggerEvent(TriggerSource.BRAIN, "deliberate_exploration", magnitude=0.85))

    influence = None
    for _ in range(20):
        influence = core.tick()

    report = core.diagnostics_report()
    print(f"mode: {report.mode}")
    print(f"exploration_modulation (Brain): {influence.exploration_modulation:.2f}")


if __name__ == "__main__":
    run()
