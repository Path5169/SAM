"""Regression tests for mail-action honesty (chunk 3).

What is real here: the IntegrationManager ledger, the ToolRegistry, ``mutation_outcome`` and the
SamMailboxProvider logic all run unmocked.
What is faked (network edge only): Gmail REST calls (``GmailApiProvider.send_message`` /
``create_draft``), ``smtplib.SMTP_SSL`` and ``imaplib.IMAP4_SSL``. No real mail is ever sent.
"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from agent_system.registry import ToolRegistry, ToolSpec
from integrations.base import mutation_outcome
from integrations.manager import IntegrationManager
from integrations.providers import GmailApiProvider, SamMailboxProvider
from security.credential_vault import CredentialVault

SAM_ADDR = "sam18112345@gmail.com"


def _manager(tmp_path: Path) -> IntegrationManager:
    vault = CredentialVault(vault_path=tmp_path / "vault.json", audit_path=tmp_path / "vault_audit.log")
    mgr = IntegrationManager(vault=vault, state_path=tmp_path / "state.json", feed_path=tmp_path / "feed.json")
    # The ledger/audit paths are not injectable; keep tests away from the real data/ directory.
    mgr._gmail_actions_path = tmp_path / "gmail_actions.json"
    mgr._gmail_actions = {}
    mgr._audit_path = tmp_path / "audit.log"
    return mgr


def _connect_sam_mailbox_oauth(mgr: IntegrationManager) -> None:
    mgr._vault.store("sam_mailbox", {"oauth_token": "tok", "access_token": "tok"})
    rec = mgr._records["sam_mailbox"]
    rec.connected = True
    rec.enabled = True
    rec.granted_scopes = ["sam_mail.read", "sam_mail.send", "sam_mail.draft"]
    rec.account_label = SAM_ADDR


# ---------------------------------------------------------------- mutation_outcome / registry

def test_mutation_outcome_flags_failed_unknown_and_ok():
    ok = mutation_outcome({"state": "COMPLETED", "message_id": "m1"})
    assert ok["success"] is True

    failed = mutation_outcome({"state": "FAILED", "error": "scope missing"})
    assert failed["success"] is False and failed["error"] == "scope missing"

    missing = mutation_outcome({"state": "MISSING_INFORMATION", "error": "recipient required"})
    assert missing["success"] is False

    unknown = mutation_outcome({"state": "UNKNOWN", "action_key": "abc123", "error": "provider timeout"})
    assert unknown["success"] is False
    assert "abc123" in unknown["error"] and "gmail.reconcile" in unknown["error"]

    # An unrecognised/absent state must never count as success.
    assert mutation_outcome({"foo": "bar"})["success"] is False


@pytest.mark.asyncio
async def test_registry_records_failed_mail_action_as_failure_not_success():
    reg = ToolRegistry()
    records = []
    reg._invoke_listeners.append(records.append)

    async def send(**_kw):
        return mutation_outcome({"state": "FAILED", "error": "gmail.send scope is not granted"})

    reg.register(ToolSpec(name="t.send", description="", fn=send))
    with pytest.raises(RuntimeError, match="scope is not granted"):
        await reg.invoke("t.send")
    assert records and records[-1].success is False


@pytest.mark.asyncio
async def test_registry_timeout_has_a_real_message():
    reg = ToolRegistry()

    async def slow(**_kw):
        await asyncio.sleep(5)

    reg.register(ToolSpec(name="t.slow", description="", fn=slow, timeout_seconds=0.05))
    with pytest.raises(TimeoutError) as info:
        await reg.invoke("t.slow")
    assert "t.slow" in str(info.value) and "NOT confirmed" in str(info.value)


# ---------------------------------------------------------------- ledger behaviour

@pytest.mark.asyncio
async def test_sam_mail_send_goes_through_ledger_and_dedupes(tmp_path, monkeypatch):
    mgr = _manager(tmp_path)
    _connect_sam_mailbox_oauth(mgr)
    calls = []

    def fake_send(self, credentials, *, to, subject, body, message_id, granted_scopes):
        calls.append((to, subject, message_id, tuple(granted_scopes)))
        return {"message_id": f"gm-{len(calls)}", "thread_id": "t", "readback": {"verified": True}}

    monkeypatch.setattr(GmailApiProvider, "send_message", fake_send)

    first = await mgr.send_sam_mail(to="a@example.com", subject="Hi", body="Hello")
    assert first["state"] == "COMPLETED" and first["provider_id"] == "sam_mailbox"
    assert mutation_outcome(first)["success"] is True
    assert calls[0][3] == ("gmail.send",)

    # Identical request inside the window: replayed, provider NOT called again.
    second = await mgr.send_sam_mail(to="A@example.com", subject="Hi", body="Hello")
    assert second["idempotent_replay"] is True and len(calls) == 1

    # Same text long after the window is a deliberate new request, not a phantom "already sent".
    mgr._gmail_actions[first["action_key"]]["updated_at"] = time.time() - 3600
    time.sleep(1.1)  # Message-ID carries a per-second nonce
    third = await mgr.send_sam_mail(to="a@example.com", subject="Hi", body="Hello")
    assert "idempotent_replay" not in third and len(calls) == 2
    assert calls[0][2] != calls[1][2], "re-send must use a fresh Message-ID"


@pytest.mark.asyncio
async def test_interrupted_send_becomes_unknown_and_blocks_a_duplicate(tmp_path, monkeypatch):
    mgr = _manager(tmp_path)
    _connect_sam_mailbox_oauth(mgr)
    calls = []
    monkeypatch.setattr(GmailApiProvider, "send_message",
                        lambda self, *a, **k: calls.append(1) or {"message_id": "x", "readback": {}})

    key = mgr._gmail_action_key("send", "a@example.com", "Hi", "Hello", "sam_mailbox")
    mgr._gmail_actions[key] = {"operation": "send", "state": "EXECUTING", "action_key": key,
                               "provider_id": "sam_mailbox", "updated_at": time.time() - 5000}

    res = await mgr.send_sam_mail(to="a@example.com", subject="Hi", body="Hello")
    assert res["state"] == "UNKNOWN" and res["idempotent_replay"] is True
    assert calls == [], "an unconfirmed earlier attempt must not trigger a second send"
    assert mutation_outcome(res)["success"] is False


@pytest.mark.asyncio
async def test_cancelled_mid_flight_marks_unknown(tmp_path, monkeypatch):
    mgr = _manager(tmp_path)
    _connect_sam_mailbox_oauth(mgr)

    def slow_send(self, credentials, **kw):
        time.sleep(0.5)
        return {"message_id": "late", "readback": {}}

    monkeypatch.setattr(GmailApiProvider, "send_message", slow_send)
    task = asyncio.create_task(mgr.send_sam_mail(to="a@example.com", subject="S", body="B"))
    await asyncio.sleep(0.15)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    rec = next(iter(mgr._gmail_actions.values()))
    assert rec["state"] == "UNKNOWN"


@pytest.mark.asyncio
async def test_sam_mail_draft_uses_draft_scope_and_ledger(tmp_path, monkeypatch):
    mgr = _manager(tmp_path)
    _connect_sam_mailbox_oauth(mgr)
    seen = {}

    def fake_draft(self, credentials, *, to, subject, body, message_id, granted_scopes):
        seen["scopes"] = list(granted_scopes)
        return {"draft_id": "d1", "message_id": "m1", "readback": {"verified": True}}

    monkeypatch.setattr(GmailApiProvider, "create_draft", fake_draft)
    res = await mgr.create_sam_mail_draft(to="a@example.com", subject="S", body="B")
    assert res["state"] == "COMPLETED" and res["draft_id"] == "d1"
    assert seen["scopes"] == ["gmail.compose"]

    rec = mgr._records["sam_mailbox"]
    rec.granted_scopes = ["sam_mail.read", "sam_mail.send"]  # draft scope revoked
    denied = await mgr.create_sam_mail_draft(to="b@example.com", subject="S2", body="B2")
    assert denied["state"] == "FAILED" and "sam_mail.draft" in denied["error"]


@pytest.mark.asyncio
async def test_sam_mail_draft_without_oauth_reports_failure(tmp_path):
    mgr = _manager(tmp_path)
    mgr._vault.store("sam_mailbox", {"email_address": SAM_ADDR, "app_password": "x"})
    rec = mgr._records["sam_mailbox"]
    rec.connected, rec.enabled = True, True
    rec.granted_scopes = ["sam_mail.read", "sam_mail.send", "sam_mail.draft"]
    res = await mgr.create_sam_mail_draft(to="a@example.com", subject="S", body="B")
    assert res["state"] == "FAILED" and "OAuth" in res["error"]


# ---------------------------------------------------------------- identity guard

@pytest.mark.asyncio
async def test_sam_mailbox_refuses_a_different_google_account(tmp_path, monkeypatch):
    mgr = _manager(tmp_path)
    monkeypatch.setenv("SAM_MAILBOX_ADDRESS", SAM_ADDR)
    monkeypatch.setattr(SamMailboxProvider, "validate_credentials", lambda self, c: "owner@gmail.com")
    with pytest.raises(PermissionError, match="SAM's mailbox must be"):
        await mgr.connect("sam_mailbox", {"oauth_token": "tok"})
    assert not mgr._vault.has_credentials("sam_mailbox")

    monkeypatch.setattr(SamMailboxProvider, "validate_credentials", lambda self, c: "SAM18112345@Gmail.com")
    entry = await mgr.connect("sam_mailbox", {"oauth_token": "tok"})
    assert entry["connected"] is True
    assert {"sam_mail.read", "sam_mail.send", "sam_mail.draft"} <= set(entry["granted_scopes"])


# ---------------------------------------------------------------- SMTP path no longer fakes "verified"

class _FakeSMTP:
    sent: list = []

    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def login(self, *a):
        pass

    def send_message(self, msg):
        _FakeSMTP.sent.append(msg)


def test_smtp_send_reports_unverified_when_not_in_sent_folder(monkeypatch):
    import smtplib
    _FakeSMTP.sent = []
    monkeypatch.setattr(smtplib, "SMTP_SSL", _FakeSMTP)
    monkeypatch.setattr(SamMailboxProvider, "_verify_sent_via_imap", staticmethod(lambda *a, **k: False))
    out = SamMailboxProvider().send_message({"email_address": SAM_ADDR, "app_password": "pw"}, to="a@example.com",
                                            subject="S", body="B", granted_scopes=["sam_mail.send"])
    assert out["verified"] is False and out["state"] == "PROVIDER_ACCEPTED"
    assert out["message_id"] == _FakeSMTP.sent[0]["Message-ID"]
    assert mutation_outcome(out)["success"] is True  # SMTP accepted it, but it is not claimed as verified


def test_smtp_send_reports_verified_only_with_sent_folder_evidence(monkeypatch):
    import smtplib
    monkeypatch.setattr(smtplib, "SMTP_SSL", _FakeSMTP)
    monkeypatch.setattr(SamMailboxProvider, "_verify_sent_via_imap", staticmethod(lambda *a, **k: True))
    out = SamMailboxProvider().send_message({"email_address": SAM_ADDR, "app_password": "pw"}, to="a@example.com",
                                            subject="S", body="B", granted_scopes=["sam_mail.send"])
    assert out["verified"] is True and out["state"] == "READBACK_VERIFIED"


class _FakeIMAP:
    found = True

    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def login(self, *a):
        return "OK", []

    def list(self):
        return "OK", [b'(\\HasNoChildren \\Sent) "/" "[Gmail]/Sent Mail"']

    def select(self, folder, readonly=False):
        return "OK", [b"1"]

    def search(self, charset, *criteria):
        return "OK", [b"1" if _FakeIMAP.found else b""]


def test_verify_sent_via_imap_finds_and_misses(monkeypatch):
    import imaplib
    monkeypatch.setattr(imaplib, "IMAP4_SSL", _FakeIMAP)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    _FakeIMAP.found = True
    assert SamMailboxProvider._verify_sent_via_imap("h", "a", "p", "<id@x>") is True
    _FakeIMAP.found = False
    assert SamMailboxProvider._verify_sent_via_imap("h", "a", "p", "<id@x>", attempts=2) is False
