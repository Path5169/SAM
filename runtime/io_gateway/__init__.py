"""
SAM IOGateway

Manages controlled exchange between SAM and external environments.
Governs intake from the outside world and output toward the outside world
while maintaining healthy, sustainable exchange.

The IOGateway exchanges.
It does not think. It does not decide. It processes.

Quick assembly:

    from io_gateway import assemble_io_gateway, IOGatewayCore

    core = assemble_io_gateway()
    await core.on_initialize()
    await core.on_activate()
    # ... SAM processes ...
    await core.on_shutdown()
"""

from io_gateway.core.io_gateway_core import IOGatewayCore
from io_gateway.core.state import IntakeThrottleMode, IOGatewayState
from io_gateway.lifecycle.lifecycle_participant import LifecyclePhase
from io_gateway.models.exchange import (
    Exchange,
    ExchangeDirection,
    ExchangePayload,
    ExchangeStatus,
)
from io_gateway.models.health import GatewayHealth, HealthReport


def assemble_io_gateway(
    global_rate: float = 200.0,
    history_size: int = 1_000,
) -> IOGatewayCore:
    """
    Factory that wires all io gateway subsystems together and returns
    a ready-to-attach IOGatewayCore.

    Component interfaces must be attached separately:

        core.attach_brain(brain)
        core.attach_event_bus(event_bus)
        # etc.

    Intake providers and output channels are registered on the returned
    IntakeEngine / OutputEngine:

        core._intake.register(my_provider)
        core._output.register(my_channel)
    """
    from io_gateway.connection.connection_manager import ConnectionManager
    from io_gateway.diagnostics.diagnostics import Diagnostics
    from io_gateway.health.health_monitor import ExchangeHealthMonitor
    from io_gateway.intake.intake_engine import IntakeEngine
    from io_gateway.output.output_engine import OutputEngine
    from io_gateway.recovery.recovery_coordinator import RecoveryCoordinator
    from io_gateway.registry.exchange_registry import ExchangeRegistry
    from io_gateway.regulation.exchange_regulator import ExchangeRegulator
    from io_gateway.regulation.policies import RegulationConfig

    config = RegulationConfig(global_tokens_per_second=global_rate)
    regulator = ExchangeRegulator(config)
    monitor = ExchangeHealthMonitor()
    diagnostics = Diagnostics(history_size=history_size)
    recovery = RecoveryCoordinator(config)
    connections = ConnectionManager()
    registry = ExchangeRegistry()

    intake = IntakeEngine(regulator=regulator, monitor=monitor, diagnostics=diagnostics)
    output = OutputEngine(
        regulator=regulator, monitor=monitor, recovery=recovery, diagnostics=diagnostics
    )

    return IOGatewayCore(
        intake_engine=intake,
        output_engine=output,
        connection_manager=connections,
        regulator=regulator,
        monitor=monitor,
        recovery=recovery,
        registry=registry,
        diagnostics=diagnostics,
    )


__all__ = [
    "IOGatewayCore",
    "IOGatewayState",
    "IntakeThrottleMode",
    "LifecyclePhase",
    "Exchange",
    "ExchangeDirection",
    "ExchangePayload",
    "ExchangeStatus",
    "GatewayHealth",
    "HealthReport",
    "assemble_io_gateway",
]
