"""Tests for OutputEngine."""

from __future__ import annotations

import asyncio

import pytest

from io_gateway.models.exchange import Exchange, ExchangeDirection, ExchangePayload, ExchangeStatus
from io_gateway.output.channels.mock_channel import MockOutputChannel
from io_gateway.output.output_engine import OutputEngine


def make_output_exchange(domain: str = "notification.push") -> Exchange:
    return Exchange(
        direction=ExchangeDirection.OUTPUT,
        domain=domain,
        destination="recipient:001",
        payload=ExchangePayload(raw={"msg": "hello"}, content_type="application/json"),
    )


class TestChannelRegistration:
    def test_registers_channel(self, output_engine: OutputEngine) -> None:
        channel = MockOutputChannel("notification.push")
        output_engine.register(channel)
        assert "notification.push" in output_engine.registered_domains

    def test_duplicate_channel_raises(self, output_engine: OutputEngine) -> None:
        c1 = MockOutputChannel("notification.push")
        c2 = MockOutputChannel("notification.push")
        output_engine.register(c1)
        with pytest.raises(ValueError):
            output_engine.register(c2)


class TestDispatch:
    async def test_dispatches_to_channel(self, output_engine: OutputEngine) -> None:
        channel = MockOutputChannel("notification.push")
        output_engine.register(channel)

        await output_engine.start()
        exchange = make_output_exchange("notification.push")
        await output_engine.enqueue(exchange)
        await asyncio.sleep(0.2)
        await output_engine.stop()

        assert len(channel.sent_packages) == 1
        assert channel.sent_packages[0].exchange_id == exchange.id

    async def test_unknown_domain_fails_exchange(
        self, output_engine: OutputEngine
    ) -> None:
        await output_engine.start()
        exchange = make_output_exchange("unknown.domain")
        await output_engine.enqueue(exchange)
        await asyncio.sleep(0.2)
        await output_engine.stop()

        assert exchange.status == ExchangeStatus.FAILED
        assert "No output channel" in (exchange.error or "")

    async def test_channel_failure_triggers_retry(
        self,
        output_engine: OutputEngine,
        recovery,
    ) -> None:
        channel = MockOutputChannel("notification.push", fail_after=0)
        output_engine.register(channel)

        await output_engine.start()
        exchange = make_output_exchange("notification.push")
        await output_engine.enqueue(exchange)
        await asyncio.sleep(0.2)
        await output_engine.stop()

        # A single channel failure schedules a retry (schedule_output_retry
        # calls exchange.mark_retrying() right after fail()), so the exchange
        # ends up RETRYING rather than terminally FAILED -- FAILED only
        # happens once retries are exhausted (see RecoveryCoordinator.
        # _mark_exhausted). This assertion previously checked FAILED, which
        # this same fail_after=0 / single-attempt scenario can never produce.
        assert exchange.status == ExchangeStatus.RETRYING
        assert len(recovery.pending_retries) == 1
