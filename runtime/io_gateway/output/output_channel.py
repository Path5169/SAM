"""
OutputChannel: the abstract interface for any external output target.

New output domains are introduced by implementing OutputChannel
and registering with the OutputEngine.
"""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from io_gateway.models.exchange import ExchangePayload


@dataclass
class OutputPackage:
    """
    A prepared, validated exchange payload ready to be sent outward.
    The channel receives this and delivers it: no further decisions.
    """

    destination: str
    payload: ExchangePayload
    domain: str
    exchange_id: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class OutputResult:
    success: bool
    exchange_id: str
    destination: str
    error: str | None = None
    response_payload: ExchangePayload | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class OutputChannel(Protocol):
    """
    Modular sink for external output.

    Implement this protocol to introduce a new output domain.
    Domain strings follow the same dot-notation as intake:
        'network.request', 'notification.push', 'user.response'
    """

    @property
    @abstractmethod
    def domain(self) -> str: ...

    @abstractmethod
    async def connect(self) -> None: ...

    @abstractmethod
    async def disconnect(self) -> None: ...

    @abstractmethod
    async def send(self, package: OutputPackage) -> OutputResult: ...

    @abstractmethod
    def is_connected(self) -> bool: ...
