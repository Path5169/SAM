"""Scenario: Threat Monitor reports an elevated threat.

Threat Monitor (detection) -> trigger -> Regulation raises caution and
alertness -> mode shifts to CAUTIOUS -> execution conservatism rises for
the (mocked) Actuation and perception sensitivity rises for the
(mocked) Perception. The Regulation module never decides what action to
take; it only changes the conditions under which the Brain decides.
"""
from regulation import RegulationCore, TriggerEvent, TriggerSource


def run() -> None:
    core = RegulationCore()
    core.initialize()
    core.activate()

    # Threat Monitor owns detection; this is its reported output, not ours.
    core.submit_trigger(TriggerEvent(TriggerSource.THREAT_MONITOR, "elevated_threat", magnitude=0.9))

    influence = None
    for _ in range(40):
        influence = core.tick()

    report = core.diagnostics_report()
    print(f"mode: {report.mode}")
    print(f"mode transitions: {[(t.from_mode.value, t.to_mode.value, t.tick) for t in report.mode_transitions_recent]}")
    print(f"caution_modulation: {influence.caution_modulation:.2f}")
    print(f"execution_conservatism (Muscular): {influence.execution_conservatism:.2f}")
    print(f"perception_sensitivity (Sensory): {influence.perception_sensitivity:.2f}")
    print(f"reflex_sensitivity (Reflex Engine): {influence.reflex_sensitivity:.2f}")


if __name__ == "__main__":
    run()
