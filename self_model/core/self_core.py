"""Self Core: the coordinator of SAM's self-awareness.

Assembles every self-awareness service into one coherent surface and
participates in the application's lifecycle. It represents the application;
it never decides what the application should do: that is the Brain's job.
"""

from self_model.capability.capability_registry import CapabilityRegistry
from self_model.core.types import (
    LifecyclePhase,
    ComponentHealth,
    ComponentStatus,
    ResourceReading,
    StateSignal,
)
from self_model.diagnostics.self_diagnostics import DiagnosticsReport, SelfDiagnostics
from self_model.identity.identity_manager import IdentityManager
from self_model.lifecycle.lifecycle_participant import LifecycleParticipant
from self_model.limitation.limitation_registry import LimitationRegistry
from self_model.components.component_awareness_manager import ComponentAwarenessManager
from self_model.components.component_interfaces import ComponentHealthReporter, ResourceReporter, StateSignalSource
from self_model.reflection.self_reflection_interface import SelfReflectionInterface, SelfReport
from self_model.resources.resource_awareness_layer import ResourceAwarenessLayer
from self_model.state.state_awareness_engine import StateAwarenessEngine


class SelfCore(LifecycleParticipant):
    SELF_COMPONENT_ID = "self_model"

    def __init__(self, application_name: str = "SAM", version: str = "0.1.0") -> None:
        self.identity = IdentityManager(application_name=application_name, version=version)
        self.capabilities = CapabilityRegistry()
        self.limitations = LimitationRegistry()
        self.components = ComponentAwarenessManager()
        self.state = StateAwarenessEngine()
        self.resources = ResourceAwarenessLayer()

        self.reflection = SelfReflectionInterface(
            identity_manager=self.identity,
            capability_registry=self.capabilities,
            limitation_registry=self.limitations,
            component_awareness_manager=self.components,
            state_awareness_engine=self.state,
            resource_awareness_layer=self.resources,
        )
        self.diagnostics = SelfDiagnostics(
            reflection=self.reflection,
            component_awareness_manager=self.components,
            limitation_registry=self.limitations,
            state_awareness_engine=self.state,
        )

        self._phase = LifecyclePhase.UNINITIALIZED

    @property
    def phase(self) -> LifecyclePhase:
        return self._phase

    # -- Lifecycle participation (HealthSupervisor governs, Self Model reacts) ---------

    def on_initialize(self) -> None:
        self._phase = LifecyclePhase.INITIALIZING
        self.identity.record_boot()
        self.components.update_status(self.SELF_COMPONENT_ID, ComponentStatus.INITIALIZING)
        self.components.update_health(self.SELF_COMPONENT_ID, ComponentHealth.HEALTHY, "initialized")

    def on_activate(self) -> None:
        self._phase = LifecyclePhase.ACTIVE
        self.components.update_status(self.SELF_COMPONENT_ID, ComponentStatus.ACTIVE)
        self.state.ingest_signal(
            StateSignal(source_component=self.SELF_COMPONENT_ID, dimension="activity", value="awake", reason="activated")
        )

    def on_suspend(self, reason: str | None = None) -> None:
        self._phase = LifecyclePhase.SUSPENDED
        self.components.update_status(self.SELF_COMPONENT_ID, ComponentStatus.IDLE)
        self.state.ingest_signal(
            StateSignal(source_component=self.SELF_COMPONENT_ID, dimension="activity", value="restricted", reason=reason)
        )

    def on_resume(self) -> None:
        self._phase = LifecyclePhase.RESUMING
        self.components.update_status(self.SELF_COMPONENT_ID, ComponentStatus.ACTIVE)
        self.state.ingest_signal(
            StateSignal(source_component=self.SELF_COMPONENT_ID, dimension="activity", value="awake", reason="resumed")
        )
        self._phase = LifecyclePhase.ACTIVE

    def on_shutdown(self, reason: str | None = None) -> None:
        self._phase = LifecyclePhase.SHUTTING_DOWN
        self.components.update_status(self.SELF_COMPONENT_ID, ComponentStatus.DISABLED)
        self.state.ingest_signal(
            StateSignal(
                source_component=self.SELF_COMPONENT_ID, dimension="activity", value="shutting_down", reason=reason
            )
        )
        self._phase = LifecyclePhase.TERMINATED

    # -- Direct signal ingestion (Event Bus delivers; Self Model only reacts) --

    def receive_state_signal(self, signal: StateSignal) -> None:
        self.state.ingest_signal(signal)

    def receive_resource_reading(self, reading: ResourceReading) -> None:
        self.resources.report(reading)

    def receive_component_health(self, component_id: str, health: ComponentHealth, reason: str | None = None) -> None:
        self.components.update_health(component_id, health, reason)

    def receive_component_status(self, component_id: str, status: ComponentStatus) -> None:
        self.components.update_status(component_id, status)

    # -- Protocol-based ingestion helpers (see components/component_interfaces.py) --

    def ingest_component_health_report(self, reporter: ComponentHealthReporter) -> None:
        self.components.update_health(reporter.get_component_id(), reporter.get_health())
        self.components.update_status(reporter.get_component_id(), reporter.get_status())

    def ingest_state_signal_source(self, source: StateSignalSource) -> None:
        self.state.ingest_signal(source.emit_state_signal())

    def ingest_resource_report(self, source: ResourceReporter) -> None:
        self.resources.report(source.report_resource())

    # -- Convenience facade ---------------------------------------------------

    def full_self_report(self) -> SelfReport:
        return self.reflection.full_self_report()

    def run_diagnostics(self) -> DiagnosticsReport:
        return self.diagnostics.run()
