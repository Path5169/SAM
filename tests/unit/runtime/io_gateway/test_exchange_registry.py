"""Tests for ExchangeRegistry."""

from __future__ import annotations

import pytest

from io_gateway.registry.exchange_registry import ExchangeCapability, ExchangeRegistry


@pytest.fixture
def reg() -> ExchangeRegistry:
    return ExchangeRegistry()


class TestRegistration:
    def test_registers_intake_domain(self, reg: ExchangeRegistry) -> None:
        reg.register("network.api", ExchangeCapability.INTAKE)
        assert reg.supports_intake("network.api")
        assert not reg.supports_output("network.api")

    def test_registers_output_domain(self, reg: ExchangeRegistry) -> None:
        reg.register("notification.push", ExchangeCapability.OUTPUT)
        assert reg.supports_output("notification.push")
        assert not reg.supports_intake("notification.push")

    def test_registers_bidirectional_domain(self, reg: ExchangeRegistry) -> None:
        reg.register("websocket.stream", ExchangeCapability.BIDIRECTIONAL)
        assert reg.supports_intake("websocket.stream")
        assert reg.supports_output("websocket.stream")

    def test_duplicate_same_capability_is_idempotent(
        self, reg: ExchangeRegistry
    ) -> None:
        reg.register("network.api", ExchangeCapability.INTAKE)
        reg.register("network.api", ExchangeCapability.INTAKE)  # no error
        assert len(reg.all_domains()) == 1

    def test_duplicate_different_capability_raises(
        self, reg: ExchangeRegistry
    ) -> None:
        reg.register("network.api", ExchangeCapability.INTAKE)
        with pytest.raises(ValueError, match="already registered"):
            reg.register("network.api", ExchangeCapability.OUTPUT)

    def test_invalid_domain_format_raises(self, reg: ExchangeRegistry) -> None:
        with pytest.raises(ValueError, match="Invalid domain"):
            reg.register("INVALID DOMAIN", ExchangeCapability.INTAKE)

        with pytest.raises(ValueError, match="Invalid domain"):
            reg.register("", ExchangeCapability.INTAKE)


class TestActivation:
    def test_deactivated_domain_not_supported(self, reg: ExchangeRegistry) -> None:
        reg.register("network.api", ExchangeCapability.INTAKE)
        reg.deactivate("network.api")
        assert not reg.supports_intake("network.api")

    def test_reactivated_domain_is_supported(self, reg: ExchangeRegistry) -> None:
        reg.register("network.api", ExchangeCapability.INTAKE)
        reg.deactivate("network.api")
        reg.activate("network.api")
        assert reg.supports_intake("network.api")


class TestValidation:
    def test_validates_registered_intake(self, reg: ExchangeRegistry) -> None:
        reg.register("network.api", ExchangeCapability.INTAKE)
        ok, _ = reg.validate_exchange_domain("network.api", "intake")
        assert ok

    def test_rejects_unregistered_domain(self, reg: ExchangeRegistry) -> None:
        ok, reason = reg.validate_exchange_domain("unknown.domain", "intake")
        assert not ok
        assert "not registered" in reason


class TestListing:
    def test_intake_domains(self, reg: ExchangeRegistry) -> None:
        reg.register("network.api", ExchangeCapability.INTAKE)
        reg.register("notification.push", ExchangeCapability.OUTPUT)
        assert "network.api" in reg.intake_domains()
        assert "notification.push" not in reg.intake_domains()

    def test_output_domains(self, reg: ExchangeRegistry) -> None:
        reg.register("network.api", ExchangeCapability.INTAKE)
        reg.register("notification.push", ExchangeCapability.OUTPUT)
        assert "notification.push" in reg.output_domains()
        assert "network.api" not in reg.output_domains()
