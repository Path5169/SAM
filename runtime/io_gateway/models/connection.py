"""
Connection record model.

A Connection represents an established channel between SAM and an external
exchange domain. The Connection Manager tracks these records.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum, auto
from typing import Any


class ConnectionState(Enum):
    DISCONNECTED = auto()
    CONNECTING = auto()
    CONNECTED = auto()
    RECONNECTING = auto()
    SUSPENDED = auto()
    TERMINATED = auto()


@dataclass
class ConnectionRecord:
    """
    Tracks the lifecycle of one exchange channel.
    Immutable once terminated.
    """

    id: str
    domain: str
    direction: str  # "intake" | "output" | "bidirectional"
    state: ConnectionState = ConnectionState.DISCONNECTED
    established_at: datetime | None = None
    last_activity_at: datetime | None = None
    disconnected_at: datetime | None = None
    consecutive_failures: int = 0
    total_failures: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def mark_connecting(self) -> None:
        self.state = ConnectionState.CONNECTING

    def mark_connected(self) -> None:
        self.state = ConnectionState.CONNECTED
        self.established_at = datetime.now(timezone.utc).replace(tzinfo=None)
        self.last_activity_at = datetime.now(timezone.utc).replace(tzinfo=None)
        self.consecutive_failures = 0

    def mark_reconnecting(self) -> None:
        self.state = ConnectionState.RECONNECTING

    def mark_suspended(self) -> None:
        self.state = ConnectionState.SUSPENDED

    def mark_terminated(self) -> None:
        self.state = ConnectionState.TERMINATED
        self.disconnected_at = datetime.now(timezone.utc).replace(tzinfo=None)

    def record_failure(self) -> None:
        self.consecutive_failures += 1
        self.total_failures += 1
        self.last_activity_at = datetime.now(timezone.utc).replace(tzinfo=None)

    def touch(self) -> None:
        self.last_activity_at = datetime.now(timezone.utc).replace(tzinfo=None)

    @property
    def is_active(self) -> bool:
        return self.state == ConnectionState.CONNECTED

    @property
    def uptime_seconds(self) -> float | None:
        if self.established_at is None:
            return None
        end = self.disconnected_at or datetime.now(timezone.utc).replace(tzinfo=None)
        return (end - self.established_at).total_seconds()
