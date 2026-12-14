"""Limitation Registry: what SAM currently cannot do.

Tracked here so the Self Model can answer "what are my limitations?"
honestly. This registry does not enforce restrictions; enforcement
belongs to whichever component owns the constrained behavior.
"""

from __future__ import annotations

import threading
from typing import Callable

from self_model.core.types import LimitationDescriptor, LimitationSeverity


class LimitationRegistry:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._limitations: dict[str, LimitationDescriptor] = {}

    def register(self, descriptor: LimitationDescriptor) -> None:
        with self._lock:
            self._limitations[descriptor.limitation_id] = descriptor

    def clear(self, limitation_id: str) -> None:
        with self._lock:
            self._limitations.pop(limitation_id, None)

    def get(self, limitation_id: str) -> LimitationDescriptor | None:
        with self._lock:
            return self._limitations.get(limitation_id)

    def list(
        self,
        severity: LimitationSeverity | None = None,
        source_component: str | None = None,
    ) -> list[LimitationDescriptor]:
        with self._lock:
            values = list(self._limitations.values())
        return [
            limitation
            for limitation in values
            if (severity is None or limitation.severity == severity)
            and (source_component is None or limitation.source_component == source_component)
        ]

    def query(self, predicate: Callable[[LimitationDescriptor], bool]) -> list[LimitationDescriptor]:
        with self._lock:
            values = list(self._limitations.values())
        return [limitation for limitation in values if predicate(limitation)]

    def restricting_capability(self, capability_id: str) -> list[LimitationDescriptor]:
        with self._lock:
            values = list(self._limitations.values())
        return [l for l in values if l.related_capability_id == capability_id]

    def is_capability_blocked(self, capability_id: str) -> bool:
        return any(
            l.severity == LimitationSeverity.BLOCKING
            for l in self.restricting_capability(capability_id)
        )
