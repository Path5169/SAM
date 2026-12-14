"""Tests for ExchangeRegulator: rate limiting and flow control."""

from __future__ import annotations

import pytest

from io_gateway.regulation.exchange_regulator import ExchangeRegulator
from io_gateway.regulation.policies import DomainPolicy, RegulationConfig


@pytest.fixture
def tight_regulator() -> ExchangeRegulator:
    config = RegulationConfig(
        global_tokens_per_second=2.0,
        global_burst_capacity=2,
        domain_policies=[
            DomainPolicy(
                domain="network.api",
                tokens_per_second=1.0,
                burst_capacity=1,
            )
        ],
    )
    return ExchangeRegulator(config)


@pytest.fixture
def open_regulator() -> ExchangeRegulator:
    config = RegulationConfig(
        global_tokens_per_second=10_000.0,
        global_burst_capacity=10_000,
    )
    return ExchangeRegulator(config)


class TestPermitIntake:
    async def test_permits_when_tokens_available(
        self, open_regulator: ExchangeRegulator
    ) -> None:
        permitted, reason = await open_regulator.permit_intake("network.api")
        assert permitted is True
        assert reason == ""

    async def test_denies_when_global_bucket_empty(
        self, tight_regulator: ExchangeRegulator
    ) -> None:
        # Exhaust the global burst (capacity=2)
        await tight_regulator.permit_intake("other.domain")
        await tight_regulator.permit_intake("other.domain")

        permitted, reason = await tight_regulator.permit_intake("network.api")
        assert permitted is False
        assert "global rate limit" in reason

    async def test_denies_when_domain_bucket_empty(
        self, tight_regulator: ExchangeRegulator
    ) -> None:
        # Global has capacity=2; domain.network.api has capacity=1
        permitted_first, _ = await tight_regulator.permit_intake("network.api")
        permitted_second, reason = await tight_regulator.permit_intake("network.api")

        assert permitted_first is True
        assert permitted_second is False
        assert "domain rate limit" in reason

    async def test_unknown_domain_uses_default_policy(
        self, open_regulator: ExchangeRegulator
    ) -> None:
        permitted, _ = await open_regulator.permit_intake("unknown.domain")
        assert permitted is True


class TestPermitOutput:
    async def test_permits_output(self, open_regulator: ExchangeRegulator) -> None:
        permitted, reason = await open_regulator.permit_output("notification.push")
        assert permitted is True
        assert reason == ""


class TestPayloadValidation:
    def test_accepts_within_limit(self, open_regulator: ExchangeRegulator) -> None:
        ok, _ = open_regulator.validate_payload_size("network.api", 1024)
        assert ok is True

    def test_rejects_exceeding_limit(self) -> None:
        config = RegulationConfig(
            domain_policies=[
                DomainPolicy(
                    domain="network.api",
                    tokens_per_second=100,
                    burst_capacity=100,
                    max_payload_bytes=100,
                )
            ]
        )
        reg = ExchangeRegulator(config)
        ok, reason = reg.validate_payload_size("network.api", 200)
        assert ok is False
        assert "exceeds" in reason


class TestEndocrineAdaptation:
    async def test_modifier_adjusts_rate(self, tight_regulator: ExchangeRegulator) -> None:
        class MockEndocrine:
            def get_regulatory_mode(self) -> str:
                return "alert"

            def get_io_throttle_modifier(self) -> float:
                return 10.0  # drastically increase rate

        tight_regulator.attach_endocrine(MockEndocrine())
        # First permit call triggers endocrine sync
        # After sync, rate is multiplied and more tokens become available
        results = [
            (await tight_regulator.permit_intake("other.domain"))[0]
            for _ in range(5)
        ]
        # At least some should be permitted after rate increase
        assert any(results)
