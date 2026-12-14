"""Python port of threat_monitor/self/SelfRegistry.ts."""

from __future__ import annotations

import time
from typing import Optional

from .types import ComponentIdentity, RegistrationEntry


class SelfRegistry:
    """Maintains authoritative knowledge of which components and
    capabilities constitute SAM's "self."

    Answers: "Does this belong to SAM?"

    Does NOT define identity. Identity belongs to the Brain.
    Does NOT make decisions. It answers membership queries.
    """

    def __init__(self) -> None:
        self._registry: dict[str, RegistrationEntry] = {}

    def register(self, identity: ComponentIdentity, capabilities: list, known_interfaces: list) -> None:
        existing = self._registry.get(identity.id)
        self._registry[identity.id] = RegistrationEntry(
            identity=identity,
            capabilities=list(capabilities),
            known_interfaces=list(known_interfaces),
            registered_at=existing.registered_at if existing else time.time() * 1000.0,
            trusted=existing.trusted if existing else True,
        )

    def revoke_trust(self, component_id: str) -> None:
        entry = self._registry.get(component_id)
        if entry is not None:
            entry.trusted = False

    def restore_trust(self, component_id: str) -> None:
        entry = self._registry.get(component_id)
        if entry is not None:
            entry.trusted = True

    def is_self(self, component_id: str) -> bool:
        entry = self._registry.get(component_id)
        return entry is not None and entry.trusted

    def is_capability_known(self, component_id: str, capability: str) -> bool:
        entry = self._registry.get(component_id)
        return entry is not None and capability in entry.capabilities

    def is_interface_known(self, component_id: str, interface_name: str) -> bool:
        entry = self._registry.get(component_id)
        return entry is not None and interface_name in entry.known_interfaces

    def get_entry(self, component_id: str) -> Optional[RegistrationEntry]:
        return self._registry.get(component_id)

    def get_all(self) -> list[RegistrationEntry]:
        return list(self._registry.values())

    def size(self) -> int:
        return len(self._registry)
