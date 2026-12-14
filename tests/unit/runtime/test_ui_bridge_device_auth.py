"""tests/unit/runtime/test_ui_bridge_device_auth.py

Unit tests for runtime.ui_bridge.server._authenticate's per-device
verification path added alongside the legacy shared master-key check (see
hub/authority.py's module docstring for why both exist).
"""
from __future__ import annotations

import json

import pytest

import hub.authority as authority
from runtime.ui_bridge.server import _authenticate


@pytest.fixture(autouse=True)
def _isolated_device_store(tmp_path, monkeypatch):
    """Point hub.authority's on-disk device registry at a scratch dir so
    these tests never touch the real data/paired_devices.json."""
    monkeypatch.setattr(authority, "_DEVICES_FILE", tmp_path / "paired_devices.json")
    yield


class _RespondingWebSocket:
    """Like _FakeWebSocket, but computes a correct/incorrect HMAC response
    to whatever challenge _authenticate actually sends, since the challenge
    is generated fresh (secrets.token_hex) on every call."""

    def __init__(self, *, device_id: str | None, key: str, corrupt_token: bool = False):
        self.sent: list[dict] = []
        self._device_id = device_id
        self._key = key
        self._corrupt = corrupt_token

    async def send(self, raw: str) -> None:
        self.sent.append(json.loads(raw))

    async def recv(self) -> str:
        challenge = self.sent[-1]["payload"]["challenge"]
        token = authority.make_auth_token(self._key, challenge)
        if self._corrupt:
            token = "0" * len(token)
        payload = {"token": token}
        if self._device_id is not None:
            payload["device_id"] = self._device_id
        return json.dumps({"type": "auth_response", "payload": payload})


@pytest.mark.asyncio
async def test_legacy_client_without_device_id_uses_master_key():
    master_key = "a" * 64
    ws = _RespondingWebSocket(device_id=None, key=master_key)
    ok, dev_id = await _authenticate(ws, master_key)
    assert ok is True
    assert dev_id is None


@pytest.mark.asyncio
async def test_paired_device_with_correct_key_succeeds():
    device_id, device_key = authority.issue_device_key("test-phone")
    master_key = "b" * 64
    ws = _RespondingWebSocket(device_id=device_id, key=device_key)
    ok, dev_id = await _authenticate(ws, master_key)
    assert ok is True
    assert dev_id == device_id


@pytest.mark.asyncio
async def test_revoked_device_fails_even_with_correct_key():
    device_id, device_key = authority.issue_device_key("test-phone")
    authority.revoke_device(device_id)
    master_key = "c" * 64
    ws = _RespondingWebSocket(device_id=device_id, key=device_key)
    ok, dev_id = await _authenticate(ws, master_key)
    assert ok is False
    assert dev_id is None
    assert ws.sent[-1]["type"] == "auth_failed"


@pytest.mark.asyncio
async def test_device_id_present_does_not_fall_back_to_master_key():
    """A revoked (or unknown) device_id must not succeed even if it somehow
    sent a token matching the hub's shared master key -- otherwise
    revocation would be silently bypassable."""
    device_id, _device_key = authority.issue_device_key("test-phone")
    authority.revoke_device(device_id)
    master_key = "d" * 64
    ws = _RespondingWebSocket(device_id=device_id, key=master_key)
    ok, dev_id = await _authenticate(ws, master_key)
    assert ok is False
    assert dev_id is None


@pytest.mark.asyncio
async def test_unknown_device_id_fails():
    master_key = "e" * 64
    ws = _RespondingWebSocket(device_id="not-a-real-device", key=master_key)
    ok, dev_id = await _authenticate(ws, master_key)
    assert ok is False
    assert dev_id is None


@pytest.mark.asyncio
async def test_wrong_token_fails():
    device_id, device_key = authority.issue_device_key("test-phone")
    master_key = "f" * 64
    ws = _RespondingWebSocket(device_id=device_id, key=device_key, corrupt_token=True)
    ok, dev_id = await _authenticate(ws, master_key)
    assert ok is False
    assert dev_id is None
