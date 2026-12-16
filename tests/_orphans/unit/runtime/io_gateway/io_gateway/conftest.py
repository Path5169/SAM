"""
Shared pytest fixtures for the IOGateway test suite.
"""

from __future__ import annotations

import pytest

from io_gateway.connection.connection_manager import ConnectionManager
from io_gateway.diagnostics.diagnostics import Diagnostics
from io_gateway.health.health_monitor import ExchangeHealthMonitor
from io_gateway.intake.intake_engine import IntakeEngine
from io_gateway.models.exchange import (
    Exchange,
    ExchangeDirection,
    ExchangePayload,
    ExchangeStatus,
)
from io_gateway.output.output_engine import OutputEngine
from io_gateway.recovery.recovery_coordinator import RecoveryCoordinator
from io_gateway.registry.exchange_registry import ExchangeRegistry
from io_gateway.regulation.exchange_regulator import ExchangeRegulator
from io_gateway.regulation.policies import RegulationConfig


@pytest.fixture
def config() -> RegulationConfig:
    return RegulationConfig(
        global_tokens_per_second=1000.0,
        global_burst_capacity=2000,
    )


@pytest.fixture
def regulator(config: RegulationConfig) -> ExchangeRegulator:
    return ExchangeRegulator(config)


@pytest.fixture
def monitor() -> ExchangeHealthMonitor:
    return ExchangeHealthMonitor()


@pytest.fixture
def diagnostics() -> Diagnostics:
    return Diagnostics()


@pytest.fixture
def recovery(config: RegulationConfig) -> RecoveryCoordinator:
    return RecoveryCoordinator(config)


@pytest.fixture
def intake_engine(
    regulator: ExchangeRegulator,
    monitor: ExchangeHealthMonitor,
    diagnostics: Diagnostics,
) -> IntakeEngine:
    return IntakeEngine(regulator=regulator, monitor=monitor, diagnostics=diagnostics)


@pytest.fixture
def output_engine(
    regulator: ExchangeRegulator,
    monitor: ExchangeHealthMonitor,
    recovery: RecoveryCoordinator,
    diagnostics: Diagnostics,
) -> OutputEngine:
    return OutputEngine(
        regulator=regulator,
        monitor=monitor,
        recovery=recovery,
        diagnostics=diagnostics,
    )


@pytest.fixture
def registry() -> ExchangeRegistry:
    return ExchangeRegistry()


@pytest.fixture
def connection_manager() -> ConnectionManager:
    return ConnectionManager()


def make_exchange(
    domain: str = "network.api",
    direction: ExchangeDirection = ExchangeDirection.INTAKE,
    status: ExchangeStatus = ExchangeStatus.PENDING,
) -> Exchange:
    return Exchange(
        direction=direction,
        domain=domain,
        payload=ExchangePayload(
            raw={"test": True},
            content_type="application/json",
        ),
        status=status,
    )
