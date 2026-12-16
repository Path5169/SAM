"""Tests for Diagnostics."""

from __future__ import annotations

import pytest

from io_gateway.diagnostics.diagnostics import Diagnostics
from io_gateway.models.exchange import ExchangeStatus
from .conftest import make_exchange


@pytest.fixture
def diag() -> Diagnostics:
    return Diagnostics()


class TestRecording:
    def test_records_started_exchange(self, diag: Diagnostics) -> None:
        exchange = make_exchange()
        diag.record_exchange_started(exchange)
        assert diag.in_flight_count() == 1

    def test_records_completed_exchange(self, diag: Diagnostics) -> None:
        exchange = make_exchange()
        diag.record_exchange_started(exchange)
        exchange.complete()
        diag.record_exchange_completed(exchange)

        assert diag.in_flight_count() == 0
        report = diag.generate_report()
        assert report.total_completed == 1

    def test_records_failed_exchange(self, diag: Diagnostics) -> None:
        exchange = make_exchange()
        diag.record_exchange_started(exchange)
        exchange.fail("connection refused")
        diag.record_exchange_completed(exchange)

        report = diag.generate_report()
        assert report.total_failed == 1

    def test_records_rejected_intake(self, diag: Diagnostics) -> None:
        diag.record_rejected_intake("network.api", "rate limit exceeded")
        report = diag.generate_report()
        assert report.total_rejected == 1
        assert len(report.recent_rejections) == 1


class TestHistory:
    def test_exchange_history_filtered_by_domain(self, diag: Diagnostics) -> None:
        ex1 = make_exchange("network.api")
        ex2 = make_exchange("user.message")
        for ex in (ex1, ex2):
            diag.record_exchange_started(ex)
            ex.complete()
            diag.record_exchange_completed(ex)

        history = diag.exchange_history(domain="network.api")
        assert len(history) == 1
        assert history[0].domain == "network.api"

    def test_exchange_history_filtered_by_status(self, diag: Diagnostics) -> None:
        ex1 = make_exchange()
        ex2 = make_exchange()
        diag.record_exchange_started(ex1)
        diag.record_exchange_started(ex2)
        ex1.complete()
        ex2.fail("error")
        diag.record_exchange_completed(ex1)
        diag.record_exchange_completed(ex2)

        failed = diag.exchange_history(status=ExchangeStatus.FAILED.name)
        assert len(failed) == 1
        assert failed[0].status == ExchangeStatus.FAILED.name


class TestReport:
    def test_report_domain_stats(self, diag: Diagnostics) -> None:
        for _ in range(3):
            ex = make_exchange("network.api")
            diag.record_exchange_started(ex)
            ex.complete()
            diag.record_exchange_completed(ex)

        report = diag.generate_report()
        assert "network.api" in report.domain_stats
        assert report.domain_stats["network.api"].get("completed", 0) == 3

    def test_throughput_is_positive(self, diag: Diagnostics) -> None:
        ex = make_exchange()
        diag.record_exchange_started(ex)
        ex.complete()
        diag.record_exchange_completed(ex)

        report = diag.generate_report()
        assert report.throughput_per_minute >= 0
