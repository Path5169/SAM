"""Mock escalation sinks used only to demonstrate what the Incident Signals would tell
the Brain, HealthSupervisor, and Regulation. None of these mocks implement those components
-- they just record what they were told, so the example scenarios can show it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from signals.incidents.models import PainStateSnapshot


@dataclass
class MockBrain:
    notifications: list[tuple[PainStateSnapshot, str]] = field(default_factory=list)

    def notify_distress(self, snapshot: PainStateSnapshot, reason: str) -> None:
        self.notifications.append((snapshot, reason))


@dataclass
class MockHealthSupervisor:
    notifications: list[tuple[PainStateSnapshot, str]] = field(default_factory=list)

    def notify_critical_strain(self, snapshot: PainStateSnapshot, reason: str) -> None:
        self.notifications.append((snapshot, reason))


@dataclass
class MockEndocrine:
    requests: list[tuple[PainStateSnapshot, str]] = field(default_factory=list)

    def request_regulatory_adjustment(self, snapshot: PainStateSnapshot, reason: str) -> None:
        self.requests.append((snapshot, reason))
