"""Scenario: Threat Escalation

    Threat
        |
    Threat Pain Generated
        |
    SEVERE Classification
        |
    HealthSupervisor Notified
        |
    Endocrine Influence Requested
"""

from __future__ import annotations

from signals.incidents import PainCategory, PainCore
from signals.incidents.escalation.framework import EscalationFramework
from signals.incidents.examples.mocks import MockEndocrine, MockHealthSupervisor
from signals.incidents.integration import ThreatPayload, evidence_from_threat_payload


def run() -> None:
    health_supervisor = MockHealthSupervisor()
    endocrine = MockEndocrine()
    core = PainCore(escalation_framework=EscalationFramework(health_supervisor_sink=health_supervisor, endocrine_sink=endocrine))
    core.lifecycle.initialize()
    core.lifecycle.activate()

    payload: ThreatPayload = {
        "threat_id": "intrusion-2291",
        "severity_hint": 0.8,
        "description": "anomalous access pattern detected",
    }
    evidence = evidence_from_threat_payload(payload)
    state = core.intake(PainCategory.THREAT, evidence)

    assert state is not None
    print("=== Threat Escalation ===")
    print(f"severity: {state.severity.name}")
    print(f"health_supervisor notified: {len(health_supervisor.notifications) > 0}")
    print(f"endocrine influence requested: {len(endocrine.requests) > 0}")


if __name__ == "__main__":
    run()
