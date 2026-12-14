"""Tests for SAM's Google ecosystem integration (OAuth2, Calendar, Drive, Contacts, PermissionEngine)."""
from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path
from unittest.mock import patch

import pytest

from agent_system.registry import ToolSpec
from integrations.manager import IntegrationManager
from integrations.oauth2 import prepare_oauth_session
from integrations.providers import (
    CalendarIcalProvider,
    GmailReauthorizationRequired,
    GoogleContactsProvider,
    GoogleDriveProvider,
)
from security.credential_vault import CredentialVault
from security.permission_engine import AutonomyMode, CapabilityTier, PermissionEngine, PolicyDecisionOutcome


class _FakeResp:
    def __init__(self, payload: dict | str, status: int = 200):
        self._raw = payload.encode("utf-8") if isinstance(payload, str) else json.dumps(payload).encode("utf-8")
        self.status = status

    def read(self, n: int = -1) -> bytes:
        return self._raw if n < 0 else self._raw[:n]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_oauth_prepare_google_providers_minimal_scopes():
    cfg = {"client_id": "test-client-id.apps.googleusercontent.com"}
    for pid, expected_scope in (
        ("gmail", "gmail.readonly"),
        ("google_calendar", "calendar.events"),
        ("google_drive", "drive.file"),
        ("google_contacts", "contacts.readonly"),
    ):
        sess = prepare_oauth_session(pid, cfg, "http://127.0.0.1:8765/oauth/callback", "st123")
        assert expected_scope in sess.auth_url
        assert "code_challenge_method=S256" in sess.auth_url
        assert sess.token_url == "https://oauth2.googleapis.com/token"


def test_calendar_create_event_verifies_readback():
    prov = CalendarIcalProvider()
    calls: list[tuple[str, str]] = []

    def fake_urlopen(req, timeout=12):
        calls.append((req.get_method(), req.full_url))
        if req.get_method() == "POST":
            return _FakeResp({"id": "evt_123", "summary": "Team Sync"})
        return _FakeResp({
            "id": "evt_123",
            "summary": "Team Sync",
            "start": {"dateTime": "2026-12-15T10:00:00Z"},
            "end": {"dateTime": "2026-12-15T11:00:00Z"},
            "htmlLink": "https://calendar.google.com/event?eid=evt_123",
        })

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        out = prov.create_event(
            {"oauth_token": "tok"},
            summary="Team Sync",
            start_iso="2026-12-15T10:00:00Z",
            end_iso="2026-12-15T11:00:00Z",
            granted_scopes=["calendar.events.read", "calendar.events.write"],
        )
    assert out["verified"] is True
    assert out["id"] == "evt_123"
    assert len(calls) == 2 and calls[0][0] == "POST" and calls[1][0] == "GET"


def test_drive_upload_verifies_readback_and_handles_revocation(tmp_path: Path):
    prov = GoogleDriveProvider()
    f = tmp_path / "notes.txt"
    f.write_text("SAM test", encoding="utf-8")

    def fake_urlopen(req, timeout=30):
        if req.get_method() == "POST":
            return _FakeResp({"id": "file_99", "name": "notes.txt"})
        return _FakeResp({"id": "file_99", "name": "notes.txt", "size": "8", "webViewLink": "https://drive.google.com/file/d/file_99"})

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        res = prov.upload_file(
            {"oauth_token": "tok"},
            local_path=str(f),
            granted_scopes=["drive.read", "drive.write"],
        )
    assert res["verified"] is True
    assert res["id"] == "file_99"

    def fake_401(req, timeout=15):
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, io.BytesIO(b""))

    with patch("urllib.request.urlopen", side_effect=fake_401):
        with pytest.raises(GmailReauthorizationRequired):
            prov.search_files({"oauth_token": "expired"}, "notes", granted_scopes=["drive.read"])


def test_contacts_search_parses_people_api():
    prov = GoogleContactsProvider()

    def fake_urlopen(req, timeout=12):
        return _FakeResp({
            "results": [
                {
                    "person": {
                        "resourceName": "people/c1",
                        "names": [{"displayName": "Ada Lovelace"}],
                        "emailAddresses": [{"value": "ada@example.com"}],
                        "phoneNumbers": [{"value": "+1-555-0100"}],
                    }
                }
            ]
        })

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        res = prov.search_contacts({"oauth_token": "tok"}, "Ada", granted_scopes=["contacts.read"])
    assert len(res) == 1
    assert res[0]["name"] == "Ada Lovelace"
    assert res[0]["emails"] == ["ada@example.com"]


def test_permission_engine_gates_google_mutations():
    pe = PermissionEngine()
    for read_tool in ("gmail.search", "calendar.list_events", "drive.search", "contacts.search"):
        res = pe.evaluate(ToolSpec(name=read_tool, description="", risk_tier="read_only"), {})
        assert res.tier == CapabilityTier.ROUTINE
        assert res.outcome == PolicyDecisionOutcome.ALLOW

    for write_tool in ("gmail.send", "calendar.create_event", "calendar.delete_event", "drive.upload_file"):
        res = pe.evaluate(ToolSpec(name=write_tool, description="", risk_tier="destructive"), {})
        assert res.tier == CapabilityTier.CONSEQUENTIAL
        assert res.outcome == PolicyDecisionOutcome.REQUIRE_APPROVAL


@pytest.mark.asyncio
async def test_integration_manager_registers_all_google_providers(tmp_path: Path):
    vault = CredentialVault(vault_path=tmp_path / "vault.json", audit_path=tmp_path / "audit.log")
    mgr = IntegrationManager(
        vault=vault,
        state_path=tmp_path / "state.json",
        feed_path=tmp_path / "feed.json",
    )
    providers = {p["id"] for p in mgr.list_integrations()}
    assert {"gmail", "google_calendar", "google_drive", "google_contacts"}.issubset(providers)
