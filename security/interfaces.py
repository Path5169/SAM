"""Integration interfaces expected by the Security module from other components.

None of the referenced components are implemented in this package. These
Protocols only declare the contract the Security module depends on, so that:

  - the Security module can be developed, tested, and shipped independently,
  - whoever implements the Brain / Event Bus / HealthSupervisor / Threat Monitor /
    Incident Signals / Reward / Idle Cycle / Maintenance /
    Actuation / Perception knows exactly what the Security module
    will call, and
  - the Security module never absorbs another component's responsibility (cognition,
    signal transport, lifecycle authority, threat analysis, pain/reward
    generation, sleep management, cleanup, action execution, perception).

`Null*` classes are permissive, side-effect-free defaults so SecurityCore can run
standalone (e.g. in tests or before other components exist). They are explicitly
NOT production identity/security decisions: real components must be wired in
via SecurityCore's constructor before SAM is exposed to a real environment.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from security.models import BoundaryEvent, BoundaryViolation, LifecycleState


@runtime_checkable
class EventBusSignaler(Protocol):
    """Owned by the Event Bus. The Security module signals boundary events;
    it does not transmit, route, or interpret signals itself."""

    def signal_boundary_event(self, event: BoundaryEvent) -> None: ...


@runtime_checkable
class HealthSupervisorLifecycleProvider(Protocol):
    """Owned by the HealthSupervisor. The HealthSupervisor is the sole authority on lifecycle
    state; the Security module only reads it to adjust exposure."""

    def current_lifecycle_state(self) -> LifecycleState: ...


@runtime_checkable
class ThreatMonitorReporter(Protocol):
    """Owned by the Threat Monitor. The Security module reports interactions it
    finds suspicious; threat analysis itself happens in the Threat Monitor."""

    def report_suspicious_interaction(self, source_id: str, detail: str) -> None: ...


@runtime_checkable
class PainSignalEmitter(Protocol):
    """Owned by the Incident Signals. The Security module reports boundary
    violations; pain generation itself happens in the Incident Signals."""

    def emit_boundary_distress(self, violation: BoundaryViolation) -> None: ...


@runtime_checkable
class RewardSignalEmitter(Protocol):
    """Owned by the Reward. The Security module reports safe, successful
    interactions; reward generation itself happens in the Reward."""

    def record_safe_interaction(self, source_id: str, capability: str) -> None: ...


@runtime_checkable
class SleepStateProvider(Protocol):
    """Owned by the Idle Cycle. The Security module reads recovery state to
    reduce exposure; sleep itself is managed elsewhere."""

    def is_recovering(self) -> bool: ...


@runtime_checkable
class MaintenanceCleanupRequester(Protocol):
    """Owned by the Maintenance. The Security module requests cleanup of
    obsolete access/trust records; cleanup execution happens elsewhere."""

    def request_cleanup(self, record_ids: list[str]) -> None: ...


@runtime_checkable
class CognitiveAccessGuard(Protocol):
    """Owned by the Brain. Confirms whether a capability maps to a cognitive
    resource so the Security module knows it needs the higher bar of protection.
    The Security module never performs cognition itself."""

    def is_cognitive_resource(self, capability: str) -> bool: ...


@runtime_checkable
class ActionInterfaceGuard(Protocol):
    """Owned by the Actuation. Confirms whether a capability maps to
    an action-execution interface. The Security module never performs actions."""

    def is_action_interface(self, capability: str) -> bool: ...


@runtime_checkable
class PerceptionInterfaceGuard(Protocol):
    """Owned by the Perception. Confirms whether a capability maps to a
    perception interface. The Security module never interprets sensory data."""

    def is_perception_interface(self, capability: str) -> bool: ...


@runtime_checkable
class IdentityVerifier(Protocol):
    """An authentication authority outside the Security module's responsibility
    (not one of SAM's currently defined components: likely a future Self Model
    or external auth integration). The Security module validates access against
    an already-established identity claim; it does not authenticate
    identities itself."""

    def verify(self, source_id: str, credential: object) -> bool: ...


@runtime_checkable
class RespiratoryExchangeValidator(Protocol):
    """Owned by the IO Gateway, which manages the actual exchange of
    data/energy across the application. The Security module validates that a
    proposed exchange is allowed to touch the boundary; it does not manage
    the exchange itself."""

    def describe_exchange(self, request_id: str) -> str: ...



# Null / no-op defaults. Permissive by design where "unknown" should not
# block operation (e.g. capability classification), and inert where the
# absence of a real component should simply mean "nothing happens yet".



class NullEventBusSignaler:
    def signal_boundary_event(self, event: BoundaryEvent) -> None:
        return None


class NullHealthSupervisorLifecycleProvider:
    def current_lifecycle_state(self) -> LifecycleState:
        return LifecycleState.ACTIVE


class NullThreatMonitorReporter:
    def report_suspicious_interaction(self, source_id: str, detail: str) -> None:
        return None


class NullPainSignalEmitter:
    def emit_boundary_distress(self, violation: BoundaryViolation) -> None:
        return None


class NullRewardSignalEmitter:
    def record_safe_interaction(self, source_id: str, capability: str) -> None:
        return None


class NullSleepStateProvider:
    def is_recovering(self) -> bool:
        return False


class NullMaintenanceCleanupRequester:
    def request_cleanup(self, record_ids: list[str]) -> None:
        return None


class NullCognitiveAccessGuard:
    def is_cognitive_resource(self, capability: str) -> bool:
        return False


class NullActionInterfaceGuard:
    def is_action_interface(self, capability: str) -> bool:
        return False


class NullPerceptionInterfaceGuard:
    def is_perception_interface(self, capability: str) -> bool:
        return False


class NullIdentityVerifier:
    def verify(self, source_id: str, credential: object) -> bool:
        return True
