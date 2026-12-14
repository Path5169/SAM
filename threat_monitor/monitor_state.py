"""Python port of threat_monitor/core/MonitorState.ts."""

from __future__ import annotations

from .types import Threat


class MonitorState:
    """Holds the live operational state of the Threat Monitor.

    Separated from ThreatMonitorCore so state can be inspected, reset, or
    snapshotted without coupling to coordination logic.
    """

    def __init__(self) -> None:
        self._active_threats: dict[str, Threat] = {}
        self._unknown_interaction_count = 0

    def add_threat(self, threat: Threat) -> None:
        self._active_threats[threat.id] = threat

    def remove_threat(self, threat_id: str) -> None:
        self._active_threats.pop(threat_id, None)

    def get_active_threats(self) -> list[Threat]:
        return list(self._active_threats.values())

    def increment_unknown_interactions(self) -> None:
        self._unknown_interaction_count += 1

    def get_unknown_interaction_count(self) -> int:
        return self._unknown_interaction_count

    def reset(self) -> None:
        self._active_threats.clear()
        self._unknown_interaction_count = 0
