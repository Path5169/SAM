"""Capability Registry: what SAM is able to do.

This registry only tracks declared capabilities. It never invokes one;
execution always belongs to whichever component owns the capability.
"""

from __future__ import annotations

import threading
from typing import Callable

from self_model.core.types import CapabilityDescriptor


class CapabilityUnknownError(KeyError):
    pass


class CapabilityRegistry:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._capabilities: dict[str, CapabilityDescriptor] = {}

    def register(self, descriptor: CapabilityDescriptor) -> None:
        with self._lock:
            self._capabilities[descriptor.capability_id] = descriptor

    def deregister(self, capability_id: str) -> None:
        with self._lock:
            self._capabilities.pop(capability_id, None)

    def enable(self, capability_id: str) -> None:
        self._set_enabled(capability_id, True)

    def disable(self, capability_id: str) -> None:
        self._set_enabled(capability_id, False)

    def _set_enabled(self, capability_id: str, enabled: bool) -> None:
        with self._lock:
            self._require(capability_id).enabled = enabled

    def get(self, capability_id: str) -> CapabilityDescriptor:
        with self._lock:
            return self._require(capability_id)

    def has(self, capability_id: str) -> bool:
        with self._lock:
            return capability_id in self._capabilities

    def list(
        self,
        component_id: str | None = None,
        category: str | None = None,
        enabled_only: bool = False,
    ) -> list[CapabilityDescriptor]:
        with self._lock:
            values = list(self._capabilities.values())
        return [
            c
            for c in values
            if (component_id is None or c.component_id == component_id)
            and (category is None or c.category == category)
            and (not enabled_only or c.enabled)
        ]

    def query(self, predicate: Callable[[CapabilityDescriptor], bool]) -> list[CapabilityDescriptor]:
        with self._lock:
            values = list(self._capabilities.values())
        return [c for c in values if predicate(c)]

    def _require(self, capability_id: str) -> CapabilityDescriptor:
        try:
            return self._capabilities[capability_id]
        except KeyError as exc:
            raise CapabilityUnknownError(capability_id) from exc
