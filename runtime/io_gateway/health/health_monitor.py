"""
ExchangeHealthMonitor: monitors io gateway integrity.

Observes exchange events, computes running metrics, and determines the
current health status of the IOGateway.

Health monitoring observes. It does not repair.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

from io_gateway.models.exchange import Exchange, ExchangeDirection
from io_gateway.models.health import (
    GatewayHealth,
    ExchangeMetrics,
    HealthReport,
    HealthThresholds,
)

logger = logging.getLogger(__name__)

HealthChangeCallback = Callable[[GatewayHealth, GatewayHealth], None]


@dataclass
class _DomainState:
    metrics: ExchangeMetrics = field(default_factory=ExchangeMetrics)
    health: GatewayHealth = GatewayHealth.HEALTHY


class ExchangeHealthMonitor:
    """
    Maintains exchange metrics and derives GatewayHealth from observable facts.

    Callbacks are invoked when health status changes, allowing the IOGatewayCore
    to propagate health events to other components without the monitor knowing about them.
    """

    def __init__(self, thresholds: HealthThresholds | None = None) -> None:
        self._thresholds = thresholds or HealthThresholds()
        self._global_metrics = ExchangeMetrics()
        self._domains: dict[str, _DomainState] = {}
        self._recent_latencies: deque[float] = deque(
            maxlen=self._thresholds.latency_window_size
        )
        self._status = GatewayHealth.HEALTHY
        self._on_health_change: list[HealthChangeCallback] = []

    # Observer registration

    def on_health_change(self, callback: HealthChangeCallback) -> None:
        self._on_health_change.append(callback)

    # Recording API (called by Engines)

    def record_intake_started(self, exchange: Exchange) -> None:
        self._global_metrics.total_intakes += 1
        self._domain(exchange.domain).metrics.total_intakes += 1
        self._global_metrics.last_updated = datetime.now(timezone.utc).replace(tzinfo=None)

    def record_intake_failure(self, domain: str, reason: str) -> None:
        self._global_metrics.failed_intakes += 1
        self._domain(domain).metrics.failed_intakes += 1
        self._reassess_domain(domain)
        self._reassess_global()

    def record_output_completed(self, exchange: Exchange) -> None:
        self._global_metrics.total_outputs += 1
        self._domain(exchange.domain).metrics.total_outputs += 1
        self._record_latency(exchange)
        self._reassess_domain(exchange.domain)
        self._reassess_global()

    def record_output_failure(self, domain: str, reason: str) -> None:
        self._global_metrics.failed_outputs += 1
        self._domain(domain).metrics.failed_outputs += 1
        self._reassess_domain(domain)
        self._reassess_global()

    def record_exchange_completed(self, exchange: Exchange) -> None:
        if exchange.direction == ExchangeDirection.INTAKE:
            self._record_latency(exchange)
            self._reassess_global()

    def record_retry(self, domain: str) -> None:
        self._global_metrics.retries += 1
        self._domain(domain).metrics.retries += 1

    # Query API

    @property
    def current_status(self) -> GatewayHealth:
        return self._status

    def get_report(self) -> HealthReport:
        issues: list[str] = []
        recommendations: list[str] = []
        t = self._thresholds

        if self._global_metrics.failure_rate >= t.critical_failure_rate:
            issues.append(
                f"Critical failure rate: {self._global_metrics.failure_rate:.1%}"
            )
            recommendations.append("Suspend non-essential exchange domains.")
        elif self._global_metrics.failure_rate >= t.degraded_failure_rate:
            issues.append(
                f"Elevated failure rate: {self._global_metrics.failure_rate:.1%}"
            )
            recommendations.append("Monitor exchange domain health closely.")

        if self._global_metrics.avg_latency_ms >= t.critical_latency_ms:
            issues.append(
                f"Critical latency: {self._global_metrics.avg_latency_ms:.0f}ms avg"
            )
            recommendations.append("Reduce exchange throughput to relieve pressure.")

        return HealthReport(
            status=self._status,
            metrics=self._global_metrics,
            issues=issues,
            recommendations=recommendations,
            domain_health={d: s.health for d, s in self._domains.items()},
        )

    # Internal

    def _domain(self, domain: str) -> _DomainState:
        if domain not in self._domains:
            self._domains[domain] = _DomainState()
        return self._domains[domain]

    def _record_latency(self, exchange: Exchange) -> None:
        if exchange.duration_ms is not None:
            self._recent_latencies.append(exchange.duration_ms)
            self._global_metrics.avg_latency_ms = (
                sum(self._recent_latencies) / len(self._recent_latencies)
            )
            self._global_metrics.peak_latency_ms = max(
                self._global_metrics.peak_latency_ms,
                exchange.duration_ms,
            )
            self._global_metrics.last_updated = datetime.now(timezone.utc).replace(tzinfo=None)

    def _reassess_domain(self, domain: str) -> None:
        state = self._domain(domain)
        rate = state.metrics.failure_rate
        t = self._thresholds
        if rate >= t.critical_failure_rate:
            state.health = GatewayHealth.CRITICAL
        elif rate >= t.unstable_failure_rate:
            state.health = GatewayHealth.UNSTABLE
        elif rate >= t.degraded_failure_rate:
            state.health = GatewayHealth.DEGRADED
        else:
            state.health = GatewayHealth.HEALTHY

    def _reassess_global(self) -> None:
        previous = self._status
        t = self._thresholds
        rate = self._global_metrics.failure_rate
        latency = self._global_metrics.avg_latency_ms

        if rate >= t.critical_failure_rate or latency >= t.critical_latency_ms:
            self._status = GatewayHealth.CRITICAL
        elif rate >= t.unstable_failure_rate:
            self._status = GatewayHealth.UNSTABLE
        elif rate >= t.degraded_failure_rate or latency >= t.degraded_latency_ms:
            self._status = GatewayHealth.DEGRADED
        else:
            self._status = GatewayHealth.HEALTHY

        if self._status != previous:
            logger.info(
                "Gateway health changed: %s → %s",
                previous.name,
                self._status.name,
            )
            for cb in self._on_health_change:
                try:
                    cb(previous, self._status)
                except Exception as exc:
                    logger.warning("Health change callback error: %s", exc)
