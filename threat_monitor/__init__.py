"""
threat_monitor -- pure-Python port of the threat_monitor component
(renamed from components/threat_monitor/threat_monitor_py/ during the
biological-metaphor dissolution pass; component_id remains
"threat_monitor" elsewhere in the composition graph, see
application/composition/paths.py). Detection -> risk -> escalation ->
quarantine pipeline for internal anomaly observations -- a distinct,
sibling concern to security/'s boundary-crossing job, not a
sub-concern of it (see security/interfaces.py's
ThreatMonitorReporter port, which treats this as an external
collaborator, not something security/ owns).

Formerly TypeScript, run out-of-process via a Node child process
bridge (see integration/bridges/node/threat_monitor_bridge.js, no longer
executed; the original .ts sources were archived and have since been
removed as verified-dead code). This package is now the live
implementation: same detection/risk/escalation/quarantine semantics,
in-process, no Node.js dependency, no JSON-RPC boundary.

Main entry point: ThreatMonitorCore, ThreatMonitorConfig, ObserveResult.
"""

from .core import ThreatMonitorCore, ThreatMonitorConfig, ObserveResult
from .monitor_state import MonitorState
from .self_registry import SelfRegistry

from .detection_engine import ThreatDetectionEngine
from .detectors import BehaviorDetector, CommunicationDetector, IntegrityDetector, LifecycleDetector

from .risk import RiskAssessmentLayer, classify_score, threat_level_order, is_at_least, max_threat_level

from .quarantine import QuarantineEngine
from .patterns import Baseline, PatternAwareness
from .monitoring import IntegrityMonitor, ComponentHealth
from .escalation import EscalationFramework
from .diagnostics import Diagnostics
from .lifecycle import LifecycleParticipant

from .types import (
    ThreatLevel,
    ObservationType,
    QuarantineAction,
    EscalationTarget,
    LifecycleState,
    ComponentIdentity,
    Observation,
    DetectionResult,
    Threat,
    EscalationSignal,
    QuarantineRecommendation,
    RegistrationEntry,
    BaselinePattern,
    BaselineDeviation,
    IntegrityReport,
)

from .interfaces import BrainEscalationReceiver, HealthSupervisorEscalationReceiver, EventBusObservationBus, ObservationHandler

__all__ = [
    "ThreatMonitorCore", "ThreatMonitorConfig", "ObserveResult",
    "MonitorState", "SelfRegistry",
    "ThreatDetectionEngine", "BehaviorDetector", "CommunicationDetector", "IntegrityDetector", "LifecycleDetector",
    "RiskAssessmentLayer", "classify_score", "threat_level_order", "is_at_least", "max_threat_level",
    "QuarantineEngine", "Baseline", "PatternAwareness",
    "IntegrityMonitor", "ComponentHealth",
    "EscalationFramework", "Diagnostics", "LifecycleParticipant",
    "ThreatLevel", "ObservationType", "QuarantineAction", "EscalationTarget", "LifecycleState",
    "ComponentIdentity", "Observation", "DetectionResult", "Threat", "EscalationSignal",
    "QuarantineRecommendation", "RegistrationEntry", "BaselinePattern", "BaselineDeviation", "IntegrityReport",
    "BrainEscalationReceiver", "HealthSupervisorEscalationReceiver", "EventBusObservationBus", "ObservationHandler",
]
