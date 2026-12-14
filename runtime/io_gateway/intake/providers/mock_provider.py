"""
MockIntakeProvider: a configurable intake provider for testing and scenario demos.

Emits a configurable stream of RawIntake objects.
Can simulate delays, failures, and connection loss.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from io_gateway.intake.intake_provider import RawIntake
from io_gateway.models.exchange import ExchangePayload


class MockIntakeProvider:
    """
    Emits pre-configured RawIntake objects at a controlled rate.
    Suitable for unit tests, integration tests, and scenario demonstrations.
    """

    def __init__(
        self,
        domain: str,
        items: list[RawIntake],
        interval_seconds: float = 0.0,
        fail_after: int | None = None,
        connect_delay: float = 0.0,
    ) -> None:
        self._domain = domain
        self._items = items
        self._interval = interval_seconds
        self._fail_after = fail_after
        self._connect_delay = connect_delay
        self._connected = False

    @property
    def domain(self) -> str:
        return self._domain

    async def connect(self) -> None:
        if self._connect_delay:
            await asyncio.sleep(self._connect_delay)
        self._connected = True

    async def disconnect(self) -> None:
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    async def intake_stream(self) -> AsyncIterator[RawIntake]:
        for i, item in enumerate(self._items):
            if self._fail_after is not None and i >= self._fail_after:
                raise RuntimeError(
                    f"MockIntakeProvider '{self._domain}' simulated failure after {i} items."
                )
            if self._interval:
                await asyncio.sleep(self._interval)
            yield item


def make_api_intake(source: str = "https://api.example.com/data") -> RawIntake:
    return RawIntake(
        source=source,
        domain="network.api",
        payload=ExchangePayload(
            raw={"result": "some external data", "status": "ok"},
            content_type="application/json",
        ),
        metadata={"endpoint": "/data", "method": "GET"},
    )


def make_user_message_intake(text: str = "Hello SAM") -> RawIntake:
    return RawIntake(
        source="user:session-001",
        domain="user.message",
        payload=ExchangePayload(raw=text, content_type="text/plain"),
        metadata={"session": "session-001"},
    )


def make_device_signal_intake(signal: str = "sensor-ready") -> RawIntake:
    return RawIntake(
        source="device:sensor-01",
        domain="device.signal",
        payload=ExchangePayload(raw=signal, content_type="text/plain"),
        metadata={"device_id": "sensor-01"},
    )
