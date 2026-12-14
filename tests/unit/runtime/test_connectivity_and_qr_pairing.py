"""Unit tests for Phase 2 (Secure Connectivity) & Phase 3 (QR Pairing)."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from hub import authority
from hub.pairing import PairingManager, PairingState
from runtime.connectivity.network import classify_remote_address, discover_network_endpoints


def test_classify_remote_address():
    assert classify_remote_address("127.0.0.1") == "loopback"
    assert classify_remote_address("::1") == "loopback"
    assert classify_remote_address("100.101.102.103") == "tailscale"
    assert classify_remote_address("192.168.1.42") == "lan"
    assert classify_remote_address("10.0.0.5") == "lan"
    assert classify_remote_address("8.8.8.8") == "external"


def test_discover_network_endpoints_never_binds_public_0000():
    with patch("runtime.connectivity.network.get_tailscale_status", return_value={
        "installed": True,
        "online": True,
        "ip": "100.88.12.34",
        "dns_name": "victus.tailnet.ts.net",
        "backend_state": "Running",
    }):
        ep = discover_network_endpoints(port=8899)
        assert ep.tailscale_ip == "100.88.12.34"
        assert ep.tailscale_online is True
        assert "127.0.0.1" in ep.bind_hosts
        assert "100.88.12.34" in ep.bind_hosts
        assert "0.0.0.0" not in ep.bind_hosts


def test_qr_pairing_lifecycle_and_replay_protection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(authority, "_HUB_DATA", tmp_path)
    monkeypatch.setattr(authority, "_DEVICES_FILE", tmp_path / "paired_devices.json")
    monkeypatch.setattr(authority, "_HUB_ID_FILE", tmp_path / "hub_id.txt")

    pm = PairingManager(default_ttl_s=60.0)
    session = pm.create_session(endpoints={"tailscale_ip": "100.64.0.1", "port": 8899})

    # QR payload must NOT contain permanent key
    qr = session.to_qr_payload()
    assert qr["v"] == 2
    assert qr["pairing_id"] == session.pairing_id
    assert "device_key" not in qr
    assert "key" not in qr
    assert session.state == PairingState.WAITING_FOR_SCAN

    # Wrong challenge rejected
    ok, reason, _ = pm.claim_session(
        pairing_id=session.pairing_id,
        challenge="wrong",
        device_name="Pixel 8",
    )
    assert not ok
    assert reason == "invalid_pairing_challenge"

    # Valid claim moves to awaiting_approval
    ok, reason, claimed = pm.claim_session(
        pairing_id=session.pairing_id,
        challenge=session.challenge,
        device_name="Pixel 8",
        device_model="Pixel 8 Pro",
    )
    assert ok
    assert reason == "awaiting_approval"
    assert claimed is not None
    assert claimed.state == PairingState.AWAITING_APPROVAL

    # Replay attempt with same pairing_id + challenge must fail
    ok_replay, reason_replay, _ = pm.claim_session(
        pairing_id=session.pairing_id,
        challenge=session.challenge,
        device_name="Attacker",
    )
    assert not ok_replay
    assert reason_replay == "pairing_already_claimed"

    # Desktop explicit approval mints per-device key
    ok_app, _, approved = pm.approve_session(session.pairing_id)
    assert ok_app
    assert approved is not None
    assert approved.state == PairingState.AUTHENTICATING
    assert approved.issued_device_id
    assert approved.issued_device_key

    # Mark connected wipes transient key from pairing session
    pm.mark_connected(session.pairing_id)
    assert session.state == PairingState.CONNECTED
    assert session.issued_device_key is None

    # Device key verifies and can be revoked
    assert authority.verify_device_token(approved.issued_device_id, "chal1", authority.make_auth_token(
        authority.get_device(approved.issued_device_id)["key"], "chal1"
    ))
    assert authority.revoke_device(approved.issued_device_id) is True
    assert authority.is_revoked(approved.issued_device_id) is True


@pytest.mark.asyncio
async def test_live_websocket_pairing_and_immediate_revocation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import websockets
    from runtime.ui_bridge.server import _authenticate, disconnect_device, _active_device_sockets

    monkeypatch.setattr(authority, "_HUB_DATA", tmp_path)
    monkeypatch.setattr(authority, "_DEVICES_FILE", tmp_path / "paired_devices.json")
    monkeypatch.setattr(authority, "_HUB_ID_FILE", tmp_path / "hub_id.txt")
    monkeypatch.setattr(authority, "_KEY_FILE", tmp_path / "hub_master.key")

    pm = PairingManager(default_ttl_s=60.0)
    monkeypatch.setattr("runtime.ui_bridge.server.get_pairing_manager", lambda: pm)
    session = pm.create_session()
    master_key = authority.get_or_create_master_key()

    server_tasks: list[asyncio.Task] = []

    async def ws_handler(ws):
        ok, dev_id = await _authenticate(ws, master_key, None)
        if not ok:
            await ws.close(code=4401)
            return
        if dev_id:
            _active_device_sockets.setdefault(dev_id, set()).add(ws)
        try:
            await ws.wait_closed()
        finally:
            if dev_id and dev_id in _active_device_sockets:
                _active_device_sockets[dev_id].discard(ws)

    async with websockets.serve(ws_handler, "127.0.0.1", 0) as srv:
        port = srv.sockets[0].getsockname()[1]

        # 1. Pair over WebSocket
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
            chal = json.loads(await ws.recv())
            assert chal["type"] == "auth_challenge"
            await ws.send(json.dumps({
                "type": "pair_request",
                "payload": {
                    "pairing_id": session.pairing_id,
                    "challenge": session.challenge,
                    "device_name": "Test Phone",
                },
            }))
            state_msg = json.loads(await ws.recv())
            assert state_msg["type"] == "pair_state"
            assert state_msg["payload"]["state"] == "awaiting_approval"

            # Simulate Desktop approval
            pm.approve_session(session.pairing_id)
            approved_msg = json.loads(await ws.recv())
            assert approved_msg["type"] == "pair_approved"
            dev_id = approved_msg["payload"]["device_id"]
            dev_key = approved_msg["payload"]["device_key"]

        # 2. Reconnect with issued device_id + key, then test immediate revocation
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws2:
            chal2 = json.loads(await ws2.recv())
            token2 = authority.make_auth_token(dev_key, chal2["payload"]["challenge"])
            await ws2.send(json.dumps({
                "type": "auth_response",
                "payload": {"device_id": dev_id, "token": token2},
            }))
            await asyncio.sleep(0.1)
            assert dev_id in _active_device_sockets and len(_active_device_sockets[dev_id]) == 1

            authority.revoke_device(dev_id)
            closed = await disconnect_device(dev_id)
            assert closed == 1
            with pytest.raises(websockets.exceptions.ConnectionClosed) as exc_info:
                await asyncio.wait_for(ws2.recv(), timeout=2.0)
            assert exc_info.value.code == 4403
