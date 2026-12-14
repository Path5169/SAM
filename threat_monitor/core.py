"""
Python port of threat_monitor/core/ThreatMonitorCore.ts.

Central coordinator of SAM's threat protection.

ThreatMonitorCore orchestrates the detection -> risk -> escalation ->
quarantine pipeline for every inbound observation. It owns no
detection logic itself -- that belongs to the specialised subsystems
it coordinates.

It answers only:
    "Is this normal?"
    "Is this harmful?"
    "How severe is the threat?"

It never asks: "What should SAM do?" -- that belongs to the Brain.

This used to be TypeScript, run out-of-process via a Node child
process (the original .ts sources have since been archived and
removed as verified-dead code -- see
application/composition/diagnostics.py's polyglot_bridge note).
It's now pure Python, in-process -- no serialization
boundary, no Node.js runtime dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .detection_engine import ThreatDetectionEngine
from .diagnostics import Diagnostics
from .escalation import EscalationFramework
from .monitor_state import MonitorState
from .interfaces import BrainEscalationReceiver, HealthSupervisorEscalationReceiver
from .lifecycle import LifecycleParticipant
from .monitoring import IntegrityMonitor
from .patterns import PatternAwareness
from .quarantine import QuarantineEngine
from .risk import RiskAssessmentLayer
from .self_registry import SelfRegistry
from .types import EscalationSignal, IntegrityReport, Observation, ComponentIdentity, QuarantineRecommendation, Threat


@dataclass
class ThreatMonitorConfig:
    brain: Optional[BrainEscalationReceiver] = None
    health_supervisor: Optional[HealthSupervisorEscalationReceiver] = None


@dataclass(frozen=True)
class ObserveResult:
    threat: Optional[Threat]
    escalations: list  # list[EscalationSignal]
    quarantine: Optional[QuarantineRecommendation]


class ThreatMonitorCore:
    def __init__(self, config: Optional[ThreatMonitorConfig] = None) -> None:
        config = config or ThreatMonitorConfig()

        self.self_registry = SelfRegistry()
        self.risk = RiskAssessmentLayer()
        self.detection = ThreatDetectionEngine(self.self_registry, self.risk)
        self.quarantine = QuarantineEngine()
        self.patterns = PatternAwareness()
        self.monitor = IntegrityMonitor()
        self.diagnostics = Diagnostics()
        self.escalation = EscalationFramework(config.brain, config.health_supervisor, self.diagnostics)
        self.lifecycle = LifecycleParticipant()
        self.state = MonitorState()

    # Lifecycle (governed by the HealthSupervisor)

    async def initialize(self) -> None:
        await self.lifecycle.on_initialize()
        await self.lifecycle.on_activate()

    async def suspend(self) -> None:
        await self.lifecycle.on_suspend()

    async def resume(self) -> None:
        await self.lifecycle.on_resume()

    async def shutdown(self) -> None:
        await self.lifecycle.on_shutdown()

    # Registration

    def register_component(self, identity: ComponentIdentity, capabilities: list, known_interfaces: list) -> None:
        """Declare an component as a trusted member of SAM."""
        self.self_registry.register(identity, capabilities, known_interfaces)

    # Primary observation pipeline

    def observe(self, observation: Observation) -> ObserveResult:
        """Submit an observation for threat evaluation.

        Pipeline:
            1. IntegrityMonitor records raw health signal.
            2. PatternAwareness updates baseline; surfaces deviations.
            3. ThreatDetectionEngine evaluates for known threat patterns.
            4. If threat found -> RiskAssessmentLayer determines routing.
            5. Escalations dispatched to Brain and/or HealthSupervisor as warranted.
            6. QuarantineEngine generates containment recommendation if needed.

        Returns null threat and empty escalations when no anomaly is
        found. Silently drops observations when the system is not
        operational.
        """
        if not self.lifecycle.is_operational():
            return ObserveResult(threat=None, escalations=[], quarantine=None)

        self.monitor.observe(observation)

        deviations = self.patterns.observe(observation)
        for dev in deviations:
            self.diagnostics.record_baseline_deviation(dev)

        threat = self.detection.evaluate(observation)
        if threat is None:
            return ObserveResult(threat=None, escalations=[], quarantine=None)

        self.state.add_threat(threat)
        self.diagnostics.record_threat(threat)

        if not self.self_registry.is_self(observation.source.id):
            self.state.increment_unknown_interactions()

        escalations: list[EscalationSignal] = []
        quarantine_rec: Optional[QuarantineRecommendation] = None

        if self.risk.should_escalate_to_brain(threat):
            escalations.append(self.escalation.escalate_to_brain(threat))

        if self.risk.should_escalate_to_health_supervisor(threat):
            escalations.append(self.escalation.escalate_to_health_supervisor(threat))
            quarantine_rec = self.quarantine.recommend(threat)
            self.escalation.forward_quarantine_recommendation(quarantine_rec)

        return ObserveResult(threat=threat, escalations=escalations, quarantine=quarantine_rec)

    # Reporting

    def get_integrity_report(self) -> IntegrityReport:
        return self.diagnostics.build_integrity_report(
            self.self_registry.size(), self.state.get_unknown_interaction_count(),
        )

    # Subsystem access (read-only by convention)

    def get_diagnostics(self) -> Diagnostics:
        return self.diagnostics

    def get_self_registry(self) -> SelfRegistry:
        return self.self_registry

    def get_monitor(self) -> IntegrityMonitor:
        return self.monitor
