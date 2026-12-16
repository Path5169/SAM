"""Tests for ConnectionManager."""

from __future__ import annotations

import pytest

from io_gateway.connection.connection_manager import ConnectionManager
from io_gateway.models.connection import ConnectionState


@pytest.fixture
def manager() -> ConnectionManager:
    return ConnectionManager()


class TestRegistration:
    def test_registers_and_returns_id(self, manager: ConnectionManager) -> None:
        conn_id = manager.register("network.api", "intake")
        assert conn_id is not None
        assert manager.get(conn_id) is not None

    def test_unregisters(self, manager: ConnectionManager) -> None:
        conn_id = manager.register("network.api", "intake")
        manager.unregister(conn_id)
        assert manager.get(conn_id) is None


class TestStateTransitions:
    def test_full_lifecycle(self, manager: ConnectionManager) -> None:
        conn_id = manager.register("network.api", "intake")
        record = manager.get(conn_id)
        assert record is not None

        manager.mark_connecting(conn_id)
        assert record.state == ConnectionState.CONNECTING

        manager.mark_connected(conn_id)
        assert record.state == ConnectionState.CONNECTED
        assert record.is_active
        assert record.established_at is not None
        assert record.consecutive_failures == 0

        manager.mark_reconnecting(conn_id)
        assert record.state == ConnectionState.RECONNECTING
        assert record.consecutive_failures == 1

        manager.mark_terminated(conn_id)
        assert record.state == ConnectionState.TERMINATED
        assert record.disconnected_at is not None

    def test_touch_updates_activity(self, manager: ConnectionManager) -> None:
        conn_id = manager.register("network.api", "intake")
        manager.mark_connected(conn_id)
        record = manager.get(conn_id)
        assert record is not None
        first_activity = record.last_activity_at

        import time
        time.sleep(0.01)
        manager.touch(conn_id)
        assert record.last_activity_at > first_activity  # type: ignore[operator]


class TestQueries:
    def test_active_connections(self, manager: ConnectionManager) -> None:
        id1 = manager.register("network.api", "intake")
        _ = manager.register("user.message", "intake")
        manager.mark_connected(id1)

        active = manager.active_connections()
        assert len(active) == 1
        assert active[0].domain == "network.api"

    def test_connections_by_domain(self, manager: ConnectionManager) -> None:
        _ = manager.register("network.api", "intake")
        _ = manager.register("network.api", "output")
        manager.register("user.message", "intake")

        api_connections = manager.connections_by_domain("network.api")
        assert len(api_connections) == 2

    def test_summary(self, manager: ConnectionManager) -> None:
        id1 = manager.register("network.api", "intake")
        manager.mark_connected(id1)
        summary = manager.summary()
        assert summary["total"] == 1
        assert summary["active"] == 1
        assert "network.api" in summary["domains"]
