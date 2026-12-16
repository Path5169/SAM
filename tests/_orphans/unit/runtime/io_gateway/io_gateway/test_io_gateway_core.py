"""
Integration tests for IOGatewayCore.

Tests that the core correctly coordinates all subsystems:
intake routing, output dispatch, lifecycle, health propagation.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from io_gateway import assemble_io_gateway
from io_gateway.intake.providers.mock_provider import (
    MockIntakeProvider,
    make_api_intake,
    make_user_message_intake,
)
from io_gateway.lifecycle.lifecycle_participant import LifecyclePhase
from io_gateway.models.exchange import Exchange, ExchangeDirection, ExchangePayload
from io_gateway.output.channels.mock_channel import MockOutputChannel
from io_gateway.registry.exchange_registry import ExchangeCapability


# Mock components

class MockBrain:
    def __init__(self) -> None:
        self.received: list[Exchange] = []

    async def receive_intake(self, exchange: Exchange) -> None:
        self.received.append(exchange)


class MockDigestive:
    def __init__(self) -> None:
        self.received: list[Exchange] = []

    async def receive_for_digestion(self, exchange: Exchange) -> None:
        self.received.append(exchange)


class MockCirculatory:
    def __init__(self) -> None:
        self.circulated: list[Exchange] = []

    async def circulate(self, exchange: Exchange) -> None:
        self.circulated.append(exchange)


class MockEventBus:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.health_changes: list[tuple[str, str]] = []

    async def signal_exchange_event(self, event_type, exchange_id, domain, metadata):
        self.events.append({"type": event_type, "domain": domain})

    async def signal_health_change(self, previous_status, current_status, report_summary):
        self.health_changes.append((previous_status, current_status))


# Fixtures

@pytest.fixture
def core():
    return assemble_io_gateway()


# Lifecycle tests

class TestLifecycle:
    async def test_initialize_sets_phase(self, core) -> None:
        await core.on_initialize()
        assert core.current_phase() == LifecyclePhase.INITIALIZING
        await core.on_shutdown()

    async def test_activate_sets_phase(self, core) -> None:
        await core.on_initialize()
        await core.on_activate()
        assert core.current_phase() == LifecyclePhase.ACTIVE
        await core.on_shutdown()

    async def test_shutdown_stops_cleanly(self, core) -> None:
        await core.on_initialize()
        await core.on_activate()
        await core.on_shutdown()
        assert core.current_phase() == LifecyclePhase.SHUTDOWN

    async def test_suspend_and_resume(self, core) -> None:
        await core.on_initialize()
        await core.on_activate()
        await core.on_suspend()
        assert core.current_phase() == LifecyclePhase.SUSPENDED
        await core.on_resume()
        assert core.current_phase() == LifecyclePhase.ACTIVE
        await core.on_shutdown()


# Intake routing tests

class TestIntakeRouting:
    async def test_intake_reaches_brain(self, core) -> None:
        brain = MockBrain()
        core.attach_brain(brain)

        provider = MockIntakeProvider(
            "user.message",
            items=[make_user_message_intake()],
        )
        core._intake.register(provider)
        core._registry.register("user.message", ExchangeCapability.INTAKE)

        await core.on_initialize()
        await core.on_activate()
        await asyncio.sleep(0.3)
        await core.on_shutdown()

        assert len(brain.received) == 1

    async def test_api_intake_reaches_digestive(self, core) -> None:
        digestive = MockDigestive()
        brain = MockBrain()
        circulatory = MockCirculatory()
        core.attach_digestive(digestive)
        core.attach_brain(brain)
        core.attach_circulatory(circulatory)

        provider = MockIntakeProvider(
            "network.api",
            items=[make_api_intake()],
        )
        core._intake.register(provider)
        core._registry.register("network.api", ExchangeCapability.INTAKE)

        await core.on_initialize()
        await core.on_activate()
        await asyncio.sleep(0.3)
        await core.on_shutdown()

        assert len(digestive.received) == 1
        assert len(brain.received) == 1
        assert len(circulatory.circulated) == 1

    async def test_event_bus_receives_intake_events(self, core) -> None:
        ns = MockEventBus()
        brain = MockBrain()
        core.attach_event_bus(ns)
        core.attach_brain(brain)

        provider = MockIntakeProvider(
            "user.message",
            items=[make_user_message_intake()],
        )
        core._intake.register(provider)
        core._registry.register("user.message", ExchangeCapability.INTAKE)

        await core.on_initialize()
        await core.on_activate()
        await asyncio.sleep(0.3)
        await core.on_shutdown()

        intake_events = [e for e in ns.events if e["type"] == "intake.completed"]
        assert len(intake_events) >= 1


# Output tests

class TestOutputRouting:
    async def test_output_dispatched_to_channel(self, core) -> None:
        channel = MockOutputChannel("notification.push")
        core._output.register(channel)
        core._registry.register("notification.push", ExchangeCapability.OUTPUT)

        await core.on_initialize()
        await core.on_activate()

        exchange = Exchange(
            direction=ExchangeDirection.OUTPUT,
            domain="notification.push",
            destination="user:001",
            payload=ExchangePayload(raw={"msg": "test"}, content_type="application/json"),
        )
        await core.enqueue_output(exchange)
        await asyncio.sleep(0.2)
        await core.on_shutdown()

        assert len(channel.sent_packages) == 1

    async def test_enqueue_intake_raises(self, core) -> None:
        await core.on_initialize()
        await core.on_activate()

        bad_exchange = Exchange(
            direction=ExchangeDirection.INTAKE,
            domain="network.api",
            payload=ExchangePayload(raw=b"", content_type="application/octet-stream"),
        )
        with pytest.raises(ValueError, match="OUTPUT"):
            await core.enqueue_output(bad_exchange)

        await core.on_shutdown()


# State tests

class TestState:
    async def test_state_reflects_registered_domains(self, core) -> None:
        core._intake.register(
            MockIntakeProvider("network.api", items=[])
        )
        core._registry.register("network.api", ExchangeCapability.INTAKE)

        await core.on_initialize()

        state = core.state
        assert "network.api" in state.active_intake_domains

        await core.on_shutdown()
