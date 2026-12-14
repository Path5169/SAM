"""
IntakeProvider: the abstract interface for any external intake source.

New intake domains (APIs, device signals, user messages, etc.) are added by
implementing IntakeProvider and registering with the IntakeEngine.
The IOGateway's internal structure is never modified.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from io_gateway.models.exchange import ExchangePayload


@dataclass
class RawIntake:
    """
    A raw, uninterpreted signal arriving from the external world.

    'Raw' is intentional: the IOGateway does not open this envelope.
    It validates structure, regulates flow, and forwards intact.
    """

    source: str
    payload: ExchangePayload
    domain: str
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class IntakeProvider(Protocol):
    """
    Modular source of external intake.

    Implement this protocol to introduce a new intake domain.
    The domain string must be unique and follow dot-notation convention:
        'network.api', 'user.message', 'device.signal', 'stream.event'
    """

    @property
    @abstractmethod
    def domain(self) -> str: ...

    @abstractmethod
    async def connect(self) -> None:
        """Establish the external channel. Idempotent."""
        ...

    @abstractmethod
    async def disconnect(self) -> None:
        """Gracefully close the external channel. Idempotent."""
        ...

    @abstractmethod
    def intake_stream(self) -> AsyncIterator[RawIntake]:
        """
        Yields RawIntake objects as they arrive from the external source.
        The generator must honour cancellation cleanly.
        """
        ...

    @abstractmethod
    def is_connected(self) -> bool: ...
