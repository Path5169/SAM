"""Resource Awareness Layer: what capacity SAM has available.

Pure observation: readings are reported by the components that own each
resource (Circulatory, Respiratory, Digestive, etc.) and never measured
directly here.
"""

from __future__ import annotations

import threading

from self_model.core.types import ResourceReading


class ResourceUnknownError(KeyError):
    pass


class ResourceAwarenessLayer:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._resources: dict[str, ResourceReading] = {}

    def report(self, reading: ResourceReading) -> None:
        with self._lock:
            self._resources[reading.resource_id] = reading

    def get(self, resource_id: str) -> ResourceReading:
        with self._lock:
            try:
                return self._resources[resource_id]
            except KeyError as exc:
                raise ResourceUnknownError(resource_id) from exc

    def list(self) -> list[ResourceReading]:
        with self._lock:
            return list(self._resources.values())

    def get_constrained(self, threshold: float = 0.9) -> list[ResourceReading]:
        with self._lock:
            values = list(self._resources.values())
        return [r for r in values if r.utilization >= threshold]
