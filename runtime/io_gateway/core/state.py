"""
IOGatewayState: tracks the current operational state of the IOGateway.

Distinct from LifecyclePhase (which is application-level) and GatewayHealth (which
is quality-level). IOGatewayState describes what the system is actively doing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum, auto
from typing import Any

from io_gateway.lifecycle.lifecycle_participant import LifecyclePhase
from io_gateway.models.health import GatewayHealth


class IntakeThrottleMode(Enum):
    """
    Operational intake/output flow mode: how aggressively the system exchanges.

    Controlled externally by the Regulation's regulatory mode.
    """

    NORMAL = auto()     # Standard exchange rate
    ELEVATED = auto()   # Alert mode: increased throughput
    REDUCED = auto()    # Recovery mode: reduced throughput
    MINIMAL = auto()    # Suspended: heartbeat-only exchanges


@dataclass
class IOGatewayState:
    """
    A snapshot of the IOGateway's current operational condition.
    """

    phase: LifecyclePhase = LifecyclePhase.INITIALIZING
    health: GatewayHealth = GatewayHealth.HEALTHY
    mode: IntakeThrottleMode = IntakeThrottleMode.NORMAL
    active_intake_domains: list[str] = field(default_factory=list)
    active_output_domains: list[str] = field(default_factory=list)
    in_flight_count: int = 0
    pending_retries: int = 0
    degraded_domains: list[str] = field(default_factory=list)
    last_exchange_at: datetime | None = None
    state_entered_at: datetime = field(default_factory=(lambda: datetime.now(timezone.utc).replace(tzinfo=None)))
    metadata: dict[str, Any] = field(default_factory=dict)

    def update_mode_from_endocrine(self, modifier: float) -> None:
        if modifier >= 1.5:
            self.mode = IntakeThrottleMode.ELEVATED
        elif modifier <= 0.3:
            self.mode = IntakeThrottleMode.MINIMAL
        elif modifier <= 0.7:
            self.mode = IntakeThrottleMode.REDUCED
        else:
            self.mode = IntakeThrottleMode.NORMAL
