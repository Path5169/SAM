"""
ConnectionManager: maintains the lifecycle of exchange channels.

Tracks connection state for every registered intake provider and output channel.
Detects interruptions. Coordinates reconnection attempts.
Provides a unified view of all active connections.

Connections should be resilient.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

from io_gateway.models.connection import ConnectionRecord, ConnectionState

logger = logging.getLogger(__name__)


class ConnectionManager:
    """
    Maintains awareness of every open exchange channel.

    The IntakeEngine and OutputEngine report connection events here.
    The IOGatewayCore queries this to assess overall connectivity.
    """

    def __init__(self) -> None:
        self._records: dict[str, ConnectionRecord] = {}

    # Registration

    def register(
        self,
        domain: str,
        direction: str,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """
        Register a new connection channel. Returns a connection ID.
        direction: 'intake' | 'output' | 'bidirectional'
        """
        conn_id = str(uuid.uuid4())
        self._records[conn_id] = ConnectionRecord(
            id=conn_id,
            domain=domain,
            direction=direction,
            metadata=metadata or {},
        )
        return conn_id

    def unregister(self, conn_id: str) -> None:
        record = self._records.pop(conn_id, None)
        if record:
            logger.debug("Connection unregistered: %s (%s)", conn_id[:8], record.domain)

    # State transitions

    def mark_connecting(self, conn_id: str) -> None:
        if record := self._records.get(conn_id):
            record.mark_connecting()

    def mark_connected(self, conn_id: str) -> None:
        if record := self._records.get(conn_id):
            record.mark_connected()
            logger.info(
                "Connection established: domain=%s id=%s",
                record.domain,
                conn_id[:8],
            )

    def mark_reconnecting(self, conn_id: str) -> None:
        if record := self._records.get(conn_id):
            record.mark_reconnecting()
            record.record_failure()
            logger.warning(
                "Connection reconnecting: domain=%s failures=%d",
                record.domain,
                record.consecutive_failures,
            )

    def mark_suspended(self, conn_id: str) -> None:
        if record := self._records.get(conn_id):
            record.mark_suspended()

    def mark_terminated(self, conn_id: str) -> None:
        if record := self._records.get(conn_id):
            record.mark_terminated()
            logger.info(
                "Connection terminated: domain=%s uptime=%.1fs",
                record.domain,
                record.uptime_seconds or 0.0,
            )

    def touch(self, conn_id: str) -> None:
        """Record activity on a connection without changing its state."""
        if record := self._records.get(conn_id):
            record.touch()

    # Queries

    def get(self, conn_id: str) -> ConnectionRecord | None:
        return self._records.get(conn_id)

    def all_connections(self) -> list[ConnectionRecord]:
        return list(self._records.values())

    def active_connections(self) -> list[ConnectionRecord]:
        return [r for r in self._records.values() if r.is_active]

    def connections_by_domain(self, domain: str) -> list[ConnectionRecord]:
        return [r for r in self._records.values() if r.domain == domain]

    def connections_by_state(self, state: ConnectionState) -> list[ConnectionRecord]:
        return [r for r in self._records.values() if r.state == state]

    @property
    def total_active(self) -> int:
        return sum(1 for r in self._records.values() if r.is_active)

    @property
    def total_failing(self) -> int:
        return sum(
            1 for r in self._records.values()
            if r.state in (ConnectionState.RECONNECTING, ConnectionState.DISCONNECTED)
            and r.total_failures > 0
        )

    def summary(self) -> dict[str, Any]:
        return {
            "total": len(self._records),
            "active": self.total_active,
            "failing": self.total_failing,
            "by_state": {
                state.name: len(self.connections_by_state(state))
                for state in ConnectionState
            },
            "domains": list({r.domain for r in self._records.values()}),
        }
