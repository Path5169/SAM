"""
Health models for the IOGateway.

These structures represent observable facts about exchange quality.
They are read by the Health Monitor and reported through Diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum, auto


class GatewayHealth(Enum):
    """
    Coarse-grained assessment of io gateway health.
    Maps loosely to biological states: steady intake/output flow → distressed intake/output flow.
    """

    HEALTHY = auto()
    DEGRADED = auto()
    UNSTABLE = auto()
    CRITICAL = auto()


@dataclass
class ExchangeMetrics:
    """
    Accumulated exchange statistics for a given scope (global or per-domain).
    """

    total_intakes: int = 0
    total_outputs: int = 0
    failed_intakes: int = 0
    failed_outputs: int = 0
    rejected_exchanges: int = 0
    retries: int = 0
    avg_latency_ms: float = 0.0
    peak_latency_ms: float = 0.0
    last_updated: datetime = field(default_factory=(lambda: datetime.now(timezone.utc).replace(tzinfo=None)))

    @property
    def total_exchanges(self) -> int:
        return self.total_intakes + self.total_outputs

    @property
    def total_failures(self) -> int:
        return self.failed_intakes + self.failed_outputs

    @property
    def failure_rate(self) -> float:
        if self.total_exchanges == 0:
            return 0.0
        return self.total_failures / self.total_exchanges


@dataclass
class HealthThresholds:
    """
    Configurable thresholds that define the boundary between health states.
    """

    degraded_failure_rate: float = 0.10
    unstable_failure_rate: float = 0.25
    critical_failure_rate: float = 0.50
    latency_window_size: int = 100
    degraded_latency_ms: float = 2_000.0
    critical_latency_ms: float = 10_000.0


@dataclass
class HealthReport:
    """
    A snapshot of io gateway health at a point in time.
    Produced by the Health Monitor; consumed by Diagnostics and component interfaces.
    """

    status: GatewayHealth
    metrics: ExchangeMetrics
    issues: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    generated_at: datetime = field(default_factory=(lambda: datetime.now(timezone.utc).replace(tzinfo=None)))
    domain_health: dict[str, GatewayHealth] = field(default_factory=dict)

    def is_healthy(self) -> bool:
        return self.status == GatewayHealth.HEALTHY

    def requires_escalation(self) -> bool:
        return self.status == GatewayHealth.CRITICAL
