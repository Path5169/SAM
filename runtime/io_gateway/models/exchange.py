"""
Exchange: the fundamental unit of io gateway activity.

An Exchange represents one discrete act of receiving from or delivering to
the world outside SAM. It carries a raw payload; interpretation belongs elsewhere.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum, auto
from typing import Any


class ExchangeDirection(Enum):
    INTAKE = auto()
    OUTPUT = auto()


class ExchangeStatus(Enum):
    PENDING = auto()
    IN_PROGRESS = auto()
    COMPLETED = auto()
    FAILED = auto()
    REJECTED = auto()
    RETRYING = auto()


@dataclass
class ExchangePayload:
    """
    Raw carrier of external content.
    Content is deliberately untyped beyond content_type: the IOGateway
    System does not parse meaning.
    """

    raw: bytes | str | dict[str, Any]
    content_type: str = "application/octet-stream"
    encoding: str = "utf-8"
    size_bytes: int = 0

    def __post_init__(self) -> None:
        if self.size_bytes == 0:
            match self.raw:
                case bytes() as b:
                    self.size_bytes = len(b)
                case str() as s:
                    self.size_bytes = len(s.encode(self.encoding))
                case dict():
                    import json
                    self.size_bytes = len(json.dumps(self.raw).encode(self.encoding))


@dataclass
class Exchange:
    """
    One act of intake/output flow: in or out.

    The IOGateway creates, tracks, and closes Exchanges.
    It never opens the payload to understand it.
    """

    direction: ExchangeDirection
    domain: str
    payload: ExchangePayload
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    source: str | None = None
    destination: str | None = None
    status: ExchangeStatus = field(default=ExchangeStatus.PENDING)
    created_at: datetime = field(default_factory=(lambda: datetime.now(timezone.utc).replace(tzinfo=None)))
    completed_at: datetime | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    retry_count: int = 0
    error: str | None = None

    def begin(self) -> None:
        self.status = ExchangeStatus.IN_PROGRESS

    def complete(self) -> None:
        self.status = ExchangeStatus.COMPLETED
        self.completed_at = datetime.now(timezone.utc).replace(tzinfo=None)

    def fail(self, reason: str) -> None:
        self.status = ExchangeStatus.FAILED
        self.error = reason
        self.completed_at = datetime.now(timezone.utc).replace(tzinfo=None)

    def reject(self, reason: str) -> None:
        self.status = ExchangeStatus.REJECTED
        self.error = reason
        self.completed_at = datetime.now(timezone.utc).replace(tzinfo=None)

    def mark_retrying(self) -> None:
        self.status = ExchangeStatus.RETRYING
        self.retry_count += 1
        self.completed_at = None
        self.error = None

    @property
    def duration_ms(self) -> float | None:
        if self.completed_at is None:
            return None
        return (self.completed_at - self.created_at).total_seconds() * 1000

    @property
    def is_terminal(self) -> bool:
        return self.status in (
            ExchangeStatus.COMPLETED,
            ExchangeStatus.FAILED,
            ExchangeStatus.REJECTED,
        )
