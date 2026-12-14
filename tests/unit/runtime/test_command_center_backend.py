from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from autonomy.task_engine.engine import TaskEngine
from autonomy.task_engine.models import TaskState
from autonomy.task_engine.sqlite_store import SQLiteTaskStore
from integrations.base import AuthFieldSpec, IntegrationItem, IntegrationProvider, ScopeSpec
from integrations.manager import IntegrationManager
from integrations.providers import GmailApiProvider, GmailReauthorizationRequired
from runtime.events.router import EventRouter
from runtime.models.events import RuntimeEvent, RuntimeEventKind
from runtime.notifications.engine import NotificationEngine
from runtime.orchestrator.context import RuntimeContext
from runtime.session.manager import SessionManager
from runtime.ui_bridge.cognitive_map import CognitiveTelemetryTracker
from runtime.ui_bridge.connection import ConnectionHandler
from security.credential_vault import CredentialVault


class _MockProvider(IntegrationProvider):
    id = "mock_mail"
    name = "Mock Mail"
    category = "email"
    description = "Mock provider for testing"
    auth_type = "api_token"
    rate_limit_seconds = 1.0
    requested_scopes = (
        ScopeSpec("mail.read", "Read Mail", "Read headers", required=True),
        ScopeSpec("mail.body", "Read Body", "Read snippets", required=False),
    )
    auth_fields = (AuthFieldSpec("token", "Token", secret=True),)

    def validate_credentials(self, credentials):
        if credentials.get("token") != "valid-secret":
            raise ValueError("Invalid token")
        return "mock@sam.local"

    def sync(self, credentials, granted_scopes):
        if "mail.read" not in granted_scopes:
            return []
        return [
            IntegrationItem(
                id="item-1",
                provider_id=self.id,
                category=self.category,
                title="Urgent: Server Maintenance",
                summary="Scheduled tonight",
                priority="urgent",
                actionable=True,
            )
        ]


def test_dpapi_credential_vault_roundtrip_and_no_plaintext(tmp_path: Path):
    vault_file = tmp_path / "vault.dpapi.json"
    audit_file = tmp_path / "audit.log"
    vault = CredentialVault(vault_path=vault_file, audit_path=audit_file)

    vault.store("email_imap", {"username": "parth@example.com", "password": "super-secret-value"})
    assert vault.has_credentials("email_imap")
    raw_disk = vault_file.read_text(encoding="utf-8")
    assert "super-secret-value" not in raw_disk
    assert "parth@example.com" not in raw_disk

    loaded = vault.load("email_imap")
    assert loaded == {"username": "parth@example.com", "password": "super-secret-value"}

    assert vault.delete("email_imap") is True
    assert not vault.has_credentials("email_imap")
    assert vault.load("email_imap") is None


@pytest.mark.asyncio
async def test_notification_engine_dedup_rate_limit_and_dismiss(tmp_path: Path):
    emitted = []
    engine = NotificationEngine(
        store_path=tmp_path / "notif.json",
        dedup_window_seconds=60.0,
        max_per_minute=2,
        on_emit=lambda r: emitted.append(r.id),
    )
    r1 = await engine.notify(
        title="Alert 1", message="First", why="Important email", source="email_imap", dedup_key="k1"
    )
    assert r1 is not None
    # Deduplicated within window
    r_dup = await engine.notify(
        title="Alert 1", message="Dup", why="Important email", source="email_imap", dedup_key="k1"
    )
    assert r_dup is None

    r2 = await engine.notify(title="Alert 2", message="Second", why="Calendar", source="cal", dedup_key="k2")
    assert r2 is not None
    # 3rd normal notification in same minute is rate limited
    r3 = await engine.notify(title="Alert 3", message="Third", why="Social", source="soc", dedup_key="k3")
    assert r3 is None
    # Urgent bypasses rate limit
    r_urg = await engine.notify(
        title="Urgent Alert", message="Critical", why="Task failed", source="task", priority="urgent", dedup_key="k4"
    )
    assert r_urg is not None
    assert engine.unread_count() == 3

    engine.mark_read(r1.id)
    assert engine.unread_count() == 2
    engine.dismiss(r2.id)
    assert len(engine.list_notifications()) == 2


@pytest.mark.asyncio
async def test_integration_manager_auth_scopes_sync_and_revoke(tmp_path: Path):
    vault = CredentialVault(vault_path=tmp_path / "vault.json", audit_path=tmp_path / "audit.log")
    notif = NotificationEngine(store_path=tmp_path / "notif.json")
    events = []

    async def pub(kind, payload):
        events.append((kind, payload))

    mgr = IntegrationManager(
        vault=vault,
        state_path=tmp_path / "state.json",
        feed_path=tmp_path / "feed.json",
        notification_engine=notif,
        event_publisher=pub,
    )
    mgr.register_provider(_MockProvider())

    with pytest.raises(ValueError):
        await mgr.connect("mock_mail", {"token": "wrong"})

    entry = await mgr.connect("mock_mail", {"token": "valid-secret"}, granted_scopes=["mail.read"])
    assert entry["connected"] is True
    assert entry["granted_scopes"] == ["mail.read"]

    items = await mgr.sync_provider("mock_mail", manual=True)
    assert len(items) == 1
    assert len(mgr.list_feed()) == 1
    assert notif.unread_count() == 1

    # Revoking scope stops sync from returning items
    mgr.update_scopes("mock_mail", [])
    items_after_revoke = await mgr.sync_provider("mock_mail", manual=True)
    assert items_after_revoke == []

    # Disconnect deletes credentials
    disc = await mgr.disconnect("mock_mail")
    assert disc["connected"] is False
    assert not vault.has_credentials("mock_mail")


def test_gmail_read_only_search_and_thread_are_scope_gated(monkeypatch):
    def fake_get_json(cls, token, path, params=None):
        if path == "messages":
            return {"messages": [{"id": "m1", "threadId": "t1"}]}
        if path.startswith("messages/"):
            return {
                "id": "m1",
                "threadId": "t1",
                "snippet": "Please review the attached update.",
                "payload": {"headers": [
                    {"name": "Subject", "value": "Project update"},
                    {"name": "From", "value": "sender@example.com"},
                    {"name": "Date", "value": "Sat, 05 Dec 2026 10:00:00 +0000"},
                ]},
            }
        if path.startswith("threads/"):
            return {"id": "t1", "messages": [{"id": "m1"}]}
        raise AssertionError(f"unexpected Gmail path: {path}")

    monkeypatch.setattr(GmailApiProvider, "_get_json", classmethod(fake_get_json))
    provider = GmailApiProvider()
    credentials = {"access_token": "test-token"}

    results = provider.search_messages(credentials, "from:sender@example.com", granted_scopes=["gmail.readonly"])
    assert results == [{
        "id": "m1",
        "thread_id": "t1",
        "subject": "Project update",
        "from": "sender@example.com",
        "date": "Sat, 05 Dec 2026 10:00:00 +0000",
        "snippet": "Please review the attached update.",
    }]

    thread = provider.read_thread(credentials, "t1", granted_scopes=["gmail.readonly"])
    assert thread["id"] == "t1"
    assert thread["messages"][0]["subject"] == "Project update"

    with pytest.raises(PermissionError):
        provider.search_messages(credentials, "in:inbox", granted_scopes=[])


def test_gmail_http_auth_failures_require_reauthorization(monkeypatch):
    import urllib.error

    def reject(*args, **kwargs):
        raise urllib.error.HTTPError(
            url="https://gmail.googleapis.com/gmail/v1/users/me/messages",
            code=401,
            msg="Unauthorized",
            hdrs=None,
            fp=None,
        )

    monkeypatch.setattr("urllib.request.urlopen", reject)
    with pytest.raises(GmailReauthorizationRequired, match="reconnect Gmail"):
        GmailApiProvider._get_json("opaque-test-token", "messages", {"q": "in:inbox"})


def test_task_engine_pause_and_resume(tmp_path: Path):
    store = SQLiteTaskStore(db_path=tmp_path / "tasks.db")
    engine = TaskEngine(store=store)
    task = engine.create_task("Inspect local logs")
    engine.transition(task, TaskState.EXECUTING, "Running")
    paused = engine.pause_task(task.task_id)
    assert paused.status == TaskState.PAUSED
    resumed = engine.resume_task(task.task_id)
    assert resumed.status == TaskState.READY


@pytest.mark.asyncio
async def test_cognitive_tracker_and_ws_handlers(tmp_path: Path):
    tracker = CognitiveTelemetryTracker()
    tracker.record_runtime_event(RuntimeEvent(kind=RuntimeEventKind.THOUGHT_STARTED, session_id="s1", payload={}))
    tracker.record_runtime_event(RuntimeEvent(kind=RuntimeEventKind.MEMORY_EVENT, session_id="s1", payload={"type": "Recall"}))

    app = MagicMock()
    app.adapters = {}
    app.llm_router = MagicMock()
    app.llm_router.describe.return_value = {"model": "qwen2.5:7b"}

    router = EventRouter()
    ctx = RuntimeContext(
        application=app,
        sessions=SessionManager(),
        router=router,
        chat=MagicMock(),
        voice_runtime=None,
        event_bridge=None,
        cognitive_tracker=tracker,
        notification_engine=NotificationEngine(store_path=tmp_path / "notif.json"),
        integration_manager=IntegrationManager(
            vault=CredentialVault(vault_path=tmp_path / "v.json", audit_path=tmp_path / "a.log"),
            state_path=tmp_path / "s.json",
            feed_path=tmp_path / "f.json",
        ),
    )

    sent = []

    async def send(msg: str):
        sent.append(json.loads(msg))

    handler = ConnectionHandler(ctx, send)
    await handler._handle_get_cognitive_topology({})
    await handler._handle_get_integrations({})
    await handler._handle_get_notifications({})
    await handler._handle_get_telemetry({})

    types = [m["type"] for m in sent]
    assert "cognitive_topology" in types
    assert "integrations" in types
    assert "notifications" in types
    assert "telemetry" in types

    topo = next(m["payload"] for m in sent if m["type"] == "cognitive_topology")
    assert len(topo["nodes"]) >= 10
    assert len(topo["edges"]) >= 10
    telem = next(m["payload"] for m in sent if m["type"] == "telemetry")
    assert "cpu_percent" in telem
    assert "task_queue_depth" in telem


@pytest.mark.asyncio
async def test_oauth2_pkce_loopback_callback_and_refresh(tmp_path: Path, monkeypatch):
    import urllib.request
    import integrations.oauth2 as oauth2
    from integrations.oauth2 import (
        generate_pkce_pair,
        prepare_oauth_session,
        start_loopback_callback_server,
        wait_for_oauth_callback,
    )

    monkeypatch.setattr(oauth2, "_google_client_cache_path", lambda: tmp_path / "google_oauth_client.json")

    verifier, challenge = generate_pkce_pair()
    assert len(verifier) >= 43
    assert len(challenge) >= 43

    state = "test-csrf-state-xyz"
    server, redirect_uri, cb_result = start_loopback_callback_server(state)
    session = prepare_oauth_session(
        "google_calendar",
        {"client_id": "test-client-id.apps.googleusercontent.com"},
        redirect_uri,
        state,
    )
    assert "accounts.google.com/o/oauth2/v2/auth" in session.auth_url
    assert "code_challenge_method=S256" in session.auth_url

    # Simulate browser redirect callback to loopback server
    def _hit_callback():
        with urllib.request.urlopen(f"{redirect_uri}?code=test-auth-code-99&state={state}", timeout=5) as resp:
            assert resp.status == 200
            return resp.read().decode("utf-8")

    body_task = asyncio.to_thread(_hit_callback)
    code, body = await asyncio.gather(wait_for_oauth_callback(server, cb_result, timeout_seconds=5.0), body_task)
    assert code == "test-auth-code-99"
    assert "SAM Authorization Complete" in body


def test_google_oauth_client_cache_excludes_client_secret(tmp_path: Path, monkeypatch):
    import integrations.oauth2 as oauth2

    cache_path = tmp_path / "google_oauth_client.json"
    monkeypatch.setattr(oauth2, "_google_client_cache_path", lambda: cache_path)

    client_id, client_secret = oauth2.extract_google_oauth_config(
        {
            "client_id": "desktop-client.apps.googleusercontent.com",
            "client_secret": "secret-that-must-not-be-cached",
        }
    )

    assert client_id == "desktop-client.apps.googleusercontent.com"
    assert client_secret == "secret-that-must-not-be-cached"
    raw = cache_path.read_text(encoding="utf-8")
    assert "desktop-client.apps.googleusercontent.com" in raw
    assert "secret-that-must-not-be-cached" not in raw

    cache_path.write_text(
        '{"client_id": "saved-client.apps.googleusercontent.com", "client_secret": "legacy-secret"}',
        encoding="utf-8",
    )
    assert oauth2.load_saved_google_oauth_client() == {
        "client_id": "saved-client.apps.googleusercontent.com",
        "client_secret": "",
    }


def test_memory_manager_shares_injected_memory_core(tmp_path: Path):
    from memory.core.memory_core import MemoryCore
    from memory.manager import MemoryManager

    shared_core = MemoryCore(db_path=str(tmp_path / "shared.db"))
    shared_core.initialize()
    mgr = MemoryManager(memory_core=shared_core)
    assert mgr.core is shared_core
    mgr.close()


def test_google_auth_manager_session_and_logout(tmp_path: Path):
    from security.google_auth import GoogleAuthManager, VAULT_KEY

    vault = CredentialVault(vault_path=tmp_path / "v.json", audit_path=tmp_path / "a.log")
    sess_file = tmp_path / "google_session.json"
    ga = GoogleAuthManager(vault=vault, session_path=sess_file)
    assert ga.get_session()["signed_in"] is False

    vault.store(VAULT_KEY, {"access_token": "tok-123"})
    ga._save_session({"email": "parth@example.com", "name": "Parth", "sub": "123"})
    ga2 = GoogleAuthManager(vault=vault, session_path=sess_file)
    assert ga2.get_session()["signed_in"] is True
    assert ga2.get_session()["user"]["email"] == "parth@example.com"

    out = ga2.logout()
    assert out["signed_in"] is False
    assert not vault.has_credentials(VAULT_KEY)


@pytest.mark.asyncio
async def test_planner_single_pass_conversational_fast_path():
    from brain.executive.planner import DeliberationContext, Planner

    calls = 0

    async def fake_llm(system, messages):
        nonlocal calls
        calls += 1
        return "Hello! Ready to assist."

    planner = Planner(llm_caller=fake_llm, identity_context=lambda: "")
    from types import SimpleNamespace
    ctx = DeliberationContext(
        signal=SimpleNamespace(salience=0.9),
        working_context={},
        active_goal=None,
        knowledge_nodes=[],
        self_state={},
        uncertainty=SimpleNamespace(summary=lambda: "low", level="low"),
        raw_input="Say hello",
    )
    plan = await planner._llm_plan(ctx)
    assert calls == 1
    assert plan.rationale == "direct_response"
    assert plan.steps[0].payload["content"] == "Hello! Ready to assist."
