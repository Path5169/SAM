"""Waste Detection Engine.

Identifies removable or obsolete elements across registered component-side
sources. Detection only identifies and classifies waste; it never
deletes anything.
"""

from __future__ import annotations

import logging
from typing import Sequence

from .interfaces import WasteSource
from .types import WasteCandidate

logger = logging.getLogger(__name__)


class WasteDetectionEngine:
    def __init__(self) -> None:
        self._sources: dict[str, WasteSource] = {}

    def register_source(self, source: WasteSource) -> None:
        self._sources[source.component_name()] = source

    def unregister_source(self, component_name: str) -> None:
        self._sources.pop(component_name, None)

    def registered_components(self) -> list[str]:
        return sorted(self._sources)

    def scan_source(self, component_name: str) -> list[WasteCandidate]:
        source = self._sources.get(component_name)
        if source is None:
            return []
        return list(source.scan_for_waste())

    def scan_all(self) -> list[WasteCandidate]:
        """Scan every registered source. A failure in one component's source
        must never prevent the others from being scanned.
        """
        candidates: list[WasteCandidate] = []
        for component_name, source in self._sources.items():
            try:
                candidates.extend(source.scan_for_waste())
            except Exception:
                logger.exception("Waste scan failed for component '%s'", component_name)
        return self.prioritize(candidates)

    @staticmethod
    def prioritize(candidates: Sequence[WasteCandidate]) -> list[WasteCandidate]:
        return sorted(
            candidates,
            key=lambda c: (c.priority.value, c.confidence),
            reverse=True,
        )
