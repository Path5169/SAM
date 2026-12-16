"""Tests for ExchangeHealthMonitor."""

from __future__ import annotations

import pytest

from io_gateway.health.health_monitor import ExchangeHealthMonitor
from io_gateway.models.health import GatewayHealth, HealthThresholds
from .conftest import make_exchange


@pytest.fixture
def tight_monitor() -> ExchangeHealthMonitor:
    return ExchangeHealthMonitor(
        HealthThresholds(
            degraded_failure_rate=0.10,
            unstable_failure_rate=0.25,
            critical_failure_rate=0.50,
        )
    )


class TestHealthStatusTransitions:
    def test_starts_healthy(self, tight_monitor: ExchangeHealthMonitor) -> None:
        assert tight_monitor.current_status == GatewayHealth.HEALTHY

    def test_degrades_on_high_failure_rate(
        self, tight_monitor: ExchangeHealthMonitor
    ) -> None:
        # 1 success, 1 failure → 50% failure rate → CRITICAL
        exchange = make_exchange()
        tight_monitor.record_intake_started(exchange)
        tight_monitor.record_intake_failure("network.api", "timeout")

        assert tight_monitor.current_status == GatewayHealth.CRITICAL

    def test_recovers_to_healthy(self, tight_monitor: ExchangeHealthMonitor) -> None:
        # Add many successes to drive failure rate down
        for _ in range(100):
            ex = make_exchange()
            tight_monitor.record_intake_started(ex)
            ex.complete()
            tight_monitor.record_exchange_completed(ex)

        assert tight_monitor.current_status == GatewayHealth.HEALTHY

    def test_health_change_callback_fires(
        self, tight_monitor: ExchangeHealthMonitor
    ) -> None:
        changes: list[tuple[GatewayHealth, GatewayHealth]] = []
        tight_monitor.on_health_change(
            lambda prev, curr: changes.append((prev, curr))
        )

        tight_monitor.record_intake_started(make_exchange())
        tight_monitor.record_intake_failure("network.api", "error")

        assert len(changes) == 1
        assert changes[0][0] == GatewayHealth.HEALTHY


class TestMetrics:
    def test_tracks_intake_count(self, monitor: ExchangeHealthMonitor) -> None:
        monitor.record_intake_started(make_exchange())
        monitor.record_intake_started(make_exchange())
        assert monitor._global_metrics.total_intakes == 2

    def test_tracks_failure_count(self, monitor: ExchangeHealthMonitor) -> None:
        monitor.record_intake_failure("network.api", "error")
        assert monitor._global_metrics.failed_intakes == 1

    def test_tracks_latency(self, monitor: ExchangeHealthMonitor) -> None:
        import time
        ex = make_exchange()
        time.sleep(0.01)
        ex.complete()
        monitor.record_exchange_completed(ex)
        assert monitor._global_metrics.avg_latency_ms > 0


class TestHealthReport:
    def test_report_includes_domain_health(
        self, tight_monitor: ExchangeHealthMonitor
    ) -> None:
        tight_monitor.record_intake_started(make_exchange("network.api"))
        tight_monitor.record_intake_failure("network.api", "error")

        report = tight_monitor.get_report()
        assert "network.api" in report.domain_health

    def test_report_includes_issues_when_critical(
        self, tight_monitor: ExchangeHealthMonitor
    ) -> None:
        tight_monitor.record_intake_started(make_exchange())
        tight_monitor.record_intake_failure("network.api", "error")

        report = tight_monitor.get_report()
        assert len(report.issues) > 0
        assert report.requires_escalation()
