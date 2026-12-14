"""Cross-component evidence adapters.

These functions shape another component's native observation into PainEvidence. They
do not evaluate or judge that observation -- e.g. the threat monitor adapter does not
decide whether a threat is real, it only carries the Threat Monitor's own
severity hint into the Incident Signals's evidence format.

The Threat Monitor is implemented in TypeScript and integrates through a
language-agnostic (JSON-shaped) contract rather than a Python interface. The
TypedDict below documents that contract on the Python side.
"""

from __future__ import annotations

from datetime import datetime
from typing import TypedDict

from .models import PainEvidence


class ThreatPayload(TypedDict, total=False):
    """JSON-shaped contract expected from the (TypeScript) Threat Monitor.

    threat_id: stable identity of the threat, used to deduplicate pain conditions.
    severity_hint: the Threat Monitor's own 0.0-1.0 estimate of how serious the threat is.
    description: human-readable summary.
    detected_at: ISO 8601 timestamp string.
    """

    threat_id: str
    severity_hint: float
    description: str
    detected_at: str


def evidence_from_threat_payload(payload: ThreatPayload) -> PainEvidence:
    detected_at = payload.get("detected_at")
    observed_at = datetime.fromisoformat(detected_at) if detected_at else None
    kwargs = {
        "source_component": "threat_monitor",
        "description": payload.get("description", "threat observation"),
        "raw_metric": payload.get("severity_hint"),
        "context": {"threat_id": payload.get("threat_id")},
        "fingerprint": f"threat:{payload.get('threat_id', 'unknown')}",
    }
    if observed_at is not None:
        kwargs["observed_at"] = observed_at
    return PainEvidence(**kwargs)


class ExecutionStrainPayload(TypedDict, total=False):
    """Execution strain observation from the Actuation.

    The Incident Signals receives this as a strain indicator only -- it does not
    evaluate whether the underlying task was executed well.
    """

    task_id: str
    failure_rate: float
    description: str


def evidence_from_execution_strain(payload: ExecutionStrainPayload) -> PainEvidence:
    return PainEvidence(
        source_component="actuation",
        description=payload.get("description", "execution strain observed"),
        raw_metric=payload.get("failure_rate"),
        context={"task_id": payload.get("task_id")},
        fingerprint=f"execution:{payload.get('task_id', 'unknown')}",
    )


class RespiratoryInstabilityPayload(TypedDict, total=False):
    """External-exchange instability observation from the IO Gateway.

    The Incident Signals receives this as an instability indicator only -- it does
    not manage the underlying exchange itself.
    """

    connection_id: str
    instability_score: float
    description: str


def evidence_from_respiratory_instability(payload: RespiratoryInstabilityPayload) -> PainEvidence:
    return PainEvidence(
        source_component="io_gateway",
        description=payload.get("description", "exchange instability observed"),
        raw_metric=payload.get("instability_score"),
        context={"connection_id": payload.get("connection_id")},
        fingerprint=f"respiratory:{payload.get('connection_id', 'unknown')}",
    )
