"""Python port of threat_monitor/types/index.ts."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum


def _now_ms() -> float:
    return time.time() * 1000.0


class ThreatLevel(str, Enum):
    NONE = "NONE"
    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class ObservationType(str, Enum):
    BEHAVIOR = "BEHAVIOR"
    COMMUNICATION = "COMMUNICATION"
    LIFECYCLE = "LIFECYCLE"
    INTEGRITY = "INTEGRITY"
    SENSORY = "SENSORY"
    EXECUTION = "EXECUTION"


class QuarantineAction(str, Enum):
    DISABLE_CAPABILITY = "DISABLE_CAPABILITY"
    ISOLATE_ORGAN = "ISOLATE_ORGAN"
    SUSPEND_INTERACTIONS = "SUSPEND_INTERACTIONS"
    HEIGHTENED_OBSERVATION = "HEIGHTENED_OBSERVATION"


class EscalationTarget(str, Enum):
    BRAIN = "BRAIN"
    HEART = "HEART"
    DIAGNOSTICS = "DIAGNOSTICS"


class LifecycleState(str, Enum):
    UNINITIALIZED = "UNINITIALIZED"
    INITIALIZING = "INITIALIZING"
    ACTIVE = "ACTIVE"
    SUSPENDED = "SUSPENDED"
    RESUMING = "RESUMING"
    SHUTTING_DOWN = "SHUTTING_DOWN"
    TERMINATED = "TERMINATED"


@dataclass(frozen=True)
class ComponentIdentity:
    id: str
    name: str
    version: str


@dataclass(frozen=True)
class Observation:
    id: str
    source: ComponentIdentity
    type: str  # ObservationType value
    payload: dict
    timestamp: float = field(default_factory=_now_ms)


@dataclass(frozen=True)
class DetectionResult:
    detected: bool
    pattern: str
    description: str
    evidence: list  # list[Observation]
    raw_score: float  # [0, 1] -- consumed by RiskAssessmentLayer


@dataclass(frozen=True)
class Threat:
    id: str
    level: str  # ThreatLevel value
    confidence: float  # [0, 1]
    source: ComponentIdentity
    pattern: str
    description: str
    detected_at: float
    evidence: list  # list[Observation]


@dataclass(frozen=True)
class EscalationSignal:
    id: str
    threat: Threat
    target: str  # EscalationTarget value
    recommendation: str
    timestamp: float


@dataclass(frozen=True)
class QuarantineRecommendation:
    id: str
    threat: Threat
    action: str  # QuarantineAction value
    target_component: ComponentIdentity
    rationale: str
    timestamp: float


@dataclass
class RegistrationEntry:
    identity: ComponentIdentity
    capabilities: list
    known_interfaces: list
    registered_at: float
    trusted: bool


@dataclass
class BaselinePattern:
    component_id: str
    metric: str
    samples: list
    mean: float
    std_dev: float
    updated_at: float


@dataclass(frozen=True)
class BaselineDeviation:
    component_id: str
    metric: str
    expected_range: tuple  # (low, high)
    observed: float
    sigma_distance: float


@dataclass(frozen=True)
class IntegrityReport:
    timestamp: float
    overall_status: str  # ThreatLevel value
    active_threats: list
    recent_escalations: list
    baseline_deviations: list
    registered_components: int
    unknown_interaction_count: int
