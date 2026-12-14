"""Self Reflection Interface: structured self-querying surface.

This is the Self Model's voice: the only place that turns raw awareness
state into the answers other components (chiefly the Brain) actually ask
for: "who am I", "what can I do", "what state am I in".
"""

from dataclasses import dataclass

from self_model.capability.capability_registry import CapabilityRegistry
from self_model.core.types import (
    CapabilityDescriptor,
    IdentityRecord,
    LimitationDescriptor,
    ComponentRecord,
    ResourceReading,
    StateSnapshot,
)
from self_model.identity.identity_manager import IdentityManager
from self_model.limitation.limitation_registry import LimitationRegistry
from self_model.components.component_awareness_manager import ComponentAwarenessManager
from self_model.resources.resource_awareness_layer import ResourceAwarenessLayer
from self_model.state.state_awareness_engine import StateAwarenessEngine


@dataclass(frozen=True)
class SelfReport:
    identity: IdentityRecord
    capabilities: list[CapabilityDescriptor]
    limitations: list[LimitationDescriptor]
    components: list[ComponentRecord]
    state: StateSnapshot
    resources: list[ResourceReading]


class SelfReflectionInterface:
    def __init__(
        self,
        identity_manager: IdentityManager,
        capability_registry: CapabilityRegistry,
        limitation_registry: LimitationRegistry,
        component_awareness_manager: ComponentAwarenessManager,
        state_awareness_engine: StateAwarenessEngine,
        resource_awareness_layer: ResourceAwarenessLayer,
    ) -> None:
        self._identity = identity_manager
        self._capabilities = capability_registry
        self._limitations = limitation_registry
        self._components = component_awareness_manager
        self._state = state_awareness_engine
        self._resources = resource_awareness_layer

    def who_am_i(self) -> IdentityRecord:
        return self._identity.get_identity()

    def what_can_i_do(self, enabled_only: bool = True) -> list[CapabilityDescriptor]:
        return self._capabilities.list(enabled_only=enabled_only)

    def what_cant_i_do(self) -> list[LimitationDescriptor]:
        return self._limitations.list()

    def what_components_do_i_have(self) -> list[ComponentRecord]:
        return self._components.list_components()

    def what_state_am_i_in(self) -> StateSnapshot:
        return self._state.get_current_state()

    def what_resources_do_i_have(self) -> list[ResourceReading]:
        return self._resources.list()

    def full_self_report(self) -> SelfReport:
        return SelfReport(
            identity=self.who_am_i(),
            capabilities=self.what_can_i_do(enabled_only=False),
            limitations=self.what_cant_i_do(),
            components=self.what_components_do_i_have(),
            state=self.what_state_am_i_in(),
            resources=self.what_resources_do_i_have(),
        )
