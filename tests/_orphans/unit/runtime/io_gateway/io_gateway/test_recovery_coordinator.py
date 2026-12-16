"""Tests for RecoveryCoordinator."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from io_gateway.models.exchange import ExchangeStatus
from io_gateway.recovery.recovery_coordinator import RecoveryCoordinator
from io_gateway.regulation.policies import RegulationConfig
from .conftest import make_exchange


@pytest.fixture
def fast_config() -> RegulationConfig:
    return RegulationConfig(
        backoff_base_seconds=0.01,
        backoff_max_seconds=0.1,
        backoff_multiplier=2.0,
    )


@pytest.fixture
def coordinator(fast_config: RegulationConfig) -> RecoveryCoordinator:
    return RecoveryCoordinator(fast_config)


class TestRetryScheduling:
    def test_schedules_first_retry(self, coordinator: RecoveryCoordinator) -> None:
        exchange = make_exchange()
        exchange.fail("timeout")

        record = coordinator.schedule_output_retry(exchange)

        assert record is not None
        assert record.attempt == 1
        assert record.exchange_id == exchange.id

    def test_exchange_marked_retrying(self, coordinator: RecoveryCoordinator) -> None:
        exchange = make_exchange()
        exchange.fail("error")
        coordinator.schedule_output_retry(exchange)

        assert exchange.status == ExchangeStatus.RETRYING
        assert exchange.retry_count == 1

    def test_returns_none_when_max_attempts_exceeded(
        self, coordinator: RecoveryCoordinator
    ) -> None:
        exchange = make_exchange()

        # Exhaust max_attempts (3 for output)
        for _ in range(3):
            exchange.fail("error")
            coordinator.schedule_output_retry(exchange)

        # On 4th attempt, schedule should return None
        exchange.fail("error")
        result = coordinator.schedule_output_retry(exchange)
        assert result is None

    def test_domain_marked_exhausted_after_max(
        self, coordinator: RecoveryCoordinator
    ) -> None:
        exchange = make_exchange("network.api")
        for _ in range(4):
            exchange.fail("error")
            coordinator.schedule_output_retry(exchange)

        assert "network.api" in coordinator.degraded_domains

    def test_exponential_backoff_increases(
        self, coordinator: RecoveryCoordinator
    ) -> None:
        ex1 = make_exchange()
        ex1.fail("e")
        r1 = coordinator.schedule_output_retry(ex1)

        ex2 = make_exchange()
        ex2.fail("e")
        _ = coordinator.schedule_output_retry(ex2)
        ex2.fail("e")
        r2b = coordinator.schedule_output_retry(ex2)

        # Second attempt should have a longer backoff than first
        assert r2b is not None and r1 is not None
        assert r2b.backoff_seconds >= r1.backoff_seconds


class TestRetryTick:
    async def test_due_retries_trigger_callbacks(
        self, coordinator: RecoveryCoordinator
    ) -> None:
        triggered: list[str] = []
        coordinator.on_retry_due(lambda ex: triggered.append(ex.id))

        exchange = make_exchange()
        exchange.fail("error")
        coordinator.schedule_output_retry(exchange)

        # Manually set next_retry_at to the past
        record = coordinator._pending[exchange.id]
        record.next_retry_at = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(seconds=1)

        await coordinator.tick()
        assert exchange.id in triggered

    async def test_tick_clears_processed_records(
        self, coordinator: RecoveryCoordinator
    ) -> None:
        exchange = make_exchange()
        exchange.fail("error")
        coordinator.schedule_output_retry(exchange)

        record = coordinator._pending[exchange.id]
        record.next_retry_at = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(seconds=1)

        await coordinator.tick()
        assert exchange.id not in coordinator._pending


class TestRecovery:
    def test_record_recovery_clears_domain(
        self, coordinator: RecoveryCoordinator
    ) -> None:
        coordinator._exhausted_domains.add("network.api")
        coordinator._consecutive_failures["network.api"] = 5

        coordinator.record_recovery("network.api")

        assert "network.api" not in coordinator.degraded_domains
        assert "network.api" not in coordinator._consecutive_failures
