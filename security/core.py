"""Security Core: central coordinator of the application's boundary layer.

The Security Core wires together the Boundary Manager, Access Control Engine,
Exposure Manager, Privacy Layer, Trust Evaluation Layer, Surface Interaction
Gateway, Boundary Diagnostics, and Lifecycle Participant into one cohesive
unit.

The Security Core protects. It does not govern, think, set goals, or interpret
meaning: those belong to the Brain and to components not yet implemented (e.g.
a future Self Model). It only ever asks: should this cross the boundary?
should this be exposed? should this remain protected?
"""

from __future__ import annotations

from typing import Any

from security.access_control import AccessControlEngine, CapabilityPolicy
from security.boundary import BoundaryManager
from security.diagnostics import BoundaryDiagnostics, DiagnosticsReport
from security.exposure import ExposureManager, ExposureProfile
from security.gateway import RouteHandler, SurfaceInteractionGateway
from security.interfaces import (
    ThreatMonitorReporter,
    MaintenanceCleanupRequester,
    EventBusSignaler,
    NullThreatMonitorReporter,
    NullMaintenanceCleanupRequester,
    NullEventBusSignaler,
    NullPainSignalEmitter,
    NullRewardSignalEmitter,
    NullSleepStateProvider,
    PainSignalEmitter,
    RewardSignalEmitter,
    SleepStateProvider,
)
from security.lifecycle import SecurityLifecycleParticipant
from security.models import AccessDecision, AccessRequest, ExposureDecision, ExposureLevel, ExposureQuery, TrustLevel
from security.privacy import PrivacyClassification, PrivacyLayer
from security.trust import TrustEvaluationLayer

_DEFAULT_STALE_RECORD_SECONDS = 60 * 60 * 24 * 30  # 30 days


class SecurityCore:
    def __init__(
        self,
        *,
        event_bus: EventBusSignaler | None = None,
        threat_monitor: ThreatMonitorReporter | None = None,
        incidents: PainSignalEmitter | None = None,
        reward: RewardSignalEmitter | None = None,
        idle_cycle: SleepStateProvider | None = None,
        maintenance: MaintenanceCleanupRequester | None = None,
    ) -> None:
        self.boundary = BoundaryManager()
        self.access_control = AccessControlEngine()
        self.exposure = ExposureManager()
        self.privacy = PrivacyLayer()
        self.trust = TrustEvaluationLayer()
        self.lifecycle = SecurityLifecycleParticipant(self.exposure)

        self._idle_cycle: SleepStateProvider = idle_cycle or NullSleepStateProvider()
        self._maintenance: MaintenanceCleanupRequester = maintenance or NullMaintenanceCleanupRequester()

        self.gateway = SurfaceInteractionGateway(
            boundary=self.boundary,
            access_control=self.access_control,
            trust=self.trust,
            event_bus=event_bus or NullEventBusSignaler(),
            threat_monitor=threat_monitor or NullThreatMonitorReporter(),
            incidents=incidents or NullPainSignalEmitter(),
            reward=reward or NullRewardSignalEmitter(),
        )
        self.diagnostics = BoundaryDiagnostics(self.boundary, self.access_control, self.exposure, self.trust)

    # -- configuration ----------------------------------------------------

    def define_capability(self, capability: str, minimum_trust: TrustLevel, description: str = "") -> None:
        """Register what trust level a capability requires before the
        Surface Interaction Gateway will let it through."""
        self.access_control.register_policy(CapabilityPolicy(capability, minimum_trust, description))

    def define_exposure(
        self, resource_id: str, level: ExposureLevel, minimized_view: dict[str, Any] | None = None
    ) -> None:
        """Register how visible a resource is, and optionally a
        data-minimized view for safe disclosure."""
        self.exposure.register_resource(ExposureProfile(resource_id, level, minimized_view))

    def define_privacy(self, field_name: str, minimum_trust: TrustLevel, redacted_value: Any = "<redacted>") -> None:
        """Register a payload field as sensitive, with the trust level
        required to see its real value."""
        self.privacy.classify(PrivacyClassification(field_name, minimum_trust, redacted_value))

    def bind_route(self, capability: str, handler: RouteHandler) -> None:
        """Wire an approved capability to the internal component that owns it.
        SecurityCore does not implement the handler: it only protects the door."""
        self.gateway.register_route(capability, handler)

    # -- runtime operations -------------------------------------------------

    def handle_request(self, request: AccessRequest) -> tuple[AccessDecision, object | None]:
        return self.gateway.receive(request)

    def query_exposure(self, resource_id: str, requester_id: str) -> ExposureDecision:
        trust = self.trust.evaluate(requester_id)
        return self.exposure.evaluate(ExposureQuery(resource_id, requester_id, trust))

    def shielded_view(self, payload: dict[str, Any], requester_id: str) -> dict[str, Any]:
        trust = self.trust.evaluate(requester_id)
        return self.privacy.shield(payload, trust)

    def sync_with_idle_cycle(self) -> None:
        """Pull the Idle Cycle's recovery state and reduce exposure
        accordingly. The Security module does not manage sleep itself."""
        self.lifecycle.apply_sleep_state(self._idle_cycle.is_recovering())

    def run_cleanup_cycle(self, older_than_seconds: float = _DEFAULT_STALE_RECORD_SECONDS) -> None:
        """Identify stale trust/access records and hand them to the
        Maintenance for cleanup. The Security module does not perform
        cleanup itself: it only purges its own local view once notified."""
        stale = self.trust.stale_records(older_than_seconds)
        if stale:
            self._maintenance.request_cleanup(stale)
            self.trust.purge(stale)

    def generate_diagnostics(self) -> DiagnosticsReport:
        return self.diagnostics.generate_report()
