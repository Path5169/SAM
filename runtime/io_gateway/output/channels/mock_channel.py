"""
MockOutputChannel: configurable output channel for tests and scenarios.
"""

from __future__ import annotations

from io_gateway.models.exchange import ExchangePayload
from io_gateway.output.output_channel import OutputPackage, OutputResult


class MockOutputChannel:
    """
    Records all outgoing packages. Can simulate failures on demand.
    """

    def __init__(
        self,
        domain: str,
        fail_after: int | None = None,
    ) -> None:
        self._domain = domain
        self._fail_after = fail_after
        self._connected = False
        self._sent: list[OutputPackage] = []

    @property
    def domain(self) -> str:
        return self._domain

    @property
    def sent_packages(self) -> list[OutputPackage]:
        return list(self._sent)

    async def connect(self) -> None:
        self._connected = True

    async def disconnect(self) -> None:
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    async def send(self, package: OutputPackage) -> OutputResult:
        if self._fail_after is not None and len(self._sent) >= self._fail_after:
            return OutputResult(
                success=False,
                exchange_id=package.exchange_id,
                destination=package.destination,
                error="MockOutputChannel simulated failure",
            )
        self._sent.append(package)
        return OutputResult(
            success=True,
            exchange_id=package.exchange_id,
            destination=package.destination,
            response_payload=ExchangePayload(
                raw={"ack": True}, content_type="application/json"
            ),
        )
