"""Tests for IntakeEngine."""

from __future__ import annotations

import asyncio

import pytest

from io_gateway.intake.intake_engine import IntakeEngine
from io_gateway.intake.providers.mock_provider import (
    MockIntakeProvider,
    make_api_intake,
    make_user_message_intake,
)
from io_gateway.models.exchange import ExchangeDirection, ExchangeStatus


class TestProviderRegistration:
    def test_registers_provider(self, intake_engine: IntakeEngine) -> None:
        provider = MockIntakeProvider("network.api", items=[])
        intake_engine.register(provider)
        assert "network.api" in intake_engine.registered_domains

    def test_duplicate_domain_raises(self, intake_engine: IntakeEngine) -> None:
        p1 = MockIntakeProvider("network.api", items=[])
        p2 = MockIntakeProvider("network.api", items=[])
        intake_engine.register(p1)
        with pytest.raises(ValueError, match="already registered"):
            intake_engine.register(p2)

    def test_unregisters_provider(self, intake_engine: IntakeEngine) -> None:
        provider = MockIntakeProvider("network.api", items=[])
        intake_engine.register(provider)
        intake_engine.unregister("network.api")
        assert "network.api" not in intake_engine.registered_domains


class TestIntakeFlow:
    async def test_produces_intake_exchanges(
        self, intake_engine: IntakeEngine
    ) -> None:
        items = [make_api_intake(), make_api_intake()]
        provider = MockIntakeProvider("network.api", items=items)
        intake_engine.register(provider)

        await intake_engine.start()
        await asyncio.sleep(0.2)

        exchanges = []
        while ex := await intake_engine.next_exchange(timeout=0.05):
            exchanges.append(ex)

        await intake_engine.stop()

        assert len(exchanges) >= 2
        for ex in exchanges:
            assert ex.direction == ExchangeDirection.INTAKE
            assert ex.domain == "network.api"
            assert ex.status == ExchangeStatus.IN_PROGRESS

    async def test_provider_failure_is_isolated(
        self, intake_engine: IntakeEngine
    ) -> None:
        # Failing provider on domain A should not stop domain B
        failing = MockIntakeProvider(
            "network.api",
            items=[make_api_intake()],
            fail_after=0,
        )
        working = MockIntakeProvider(
            "user.message",
            items=[make_user_message_intake(), make_user_message_intake()],
            interval_seconds=0.05,
        )
        intake_engine.register(failing)
        intake_engine.register(working)

        await intake_engine.start()
        await asyncio.sleep(0.4)

        exchanges = []
        while ex := await intake_engine.next_exchange(timeout=0.05):
            exchanges.append(ex)

        await intake_engine.stop()

        user_exchanges = [e for e in exchanges if e.domain == "user.message"]
        assert len(user_exchanges) >= 1

    async def test_rate_limited_intakes_are_rejected(
        self,
        monitor,
        diagnostics,
    ) -> None:
        from io_gateway.intake.intake_engine import IntakeEngine
        from io_gateway.regulation.exchange_regulator import ExchangeRegulator
        from io_gateway.regulation.policies import RegulationConfig

        tight_config = RegulationConfig(
            global_tokens_per_second=1.0,
            global_burst_capacity=1,
        )
        tight_reg = ExchangeRegulator(tight_config)
        engine = IntakeEngine(
            regulator=tight_reg, monitor=monitor, diagnostics=diagnostics
        )

        items = [make_api_intake() for _ in range(10)]
        provider = MockIntakeProvider("network.api", items=items)
        engine.register(provider)

        await engine.start()
        await asyncio.sleep(0.2)
        await engine.stop()

        report = diagnostics.generate_report()
        assert report.total_rejected > 0
