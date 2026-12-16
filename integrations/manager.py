"""integrations/manager.py

Authoritative manager for external/local integrations, scopes, DPAPI credentials,
rate-limited background synchronization, and intelligence feed ingestion.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
import urllib.error
from pathlib import Path
from typing import Any, Callable

from config.app_paths import data_root
from security.credential_vault import CredentialVault

from .base import IntegrationItem, IntegrationProvider, IntegrationRecord
from .providers import (
    BrowserActivityProvider,
    CalendarIcalProvider,
    CloudStorageProvider,
    EmailImapProvider,
    GmailApiProvider,
    GmailReauthorizationRequired,
    GoogleContactsProvider,
    GoogleDriveProvider,
    SamMailboxProvider,
    SocialFeedProvider,
)

logger = logging.getLogger("sam.integrations.manager")


class IntegrationManager:
    """Manages authorized integrations, DPAPI credentials, and background sync."""

    def __init__(
        self,
        vault: CredentialVault | None = None,
        state_path: Path | None = None,
        feed_path: Path | None = None,
        notification_engine: Any = None,
        event_publisher: Callable[[str, dict[str, Any]], Any] | None = None,
    ) -> None:
        base = data_root() / "data"
        base.mkdir(parents=True, exist_ok=True)
        self._vault = vault or CredentialVault()
        self._state_path = state_path or (base / "integrations_state.json")
        self._feed_path = feed_path or (base / "intelligence_feed.json")
        self._audit_path = base / "audit.log"
        self._gmail_actions_path = base / "gmail_actions.json"
        self._gmail_actions: dict[str, dict[str, Any]] = {}
        self._notifications = notification_engine
        self._event_publisher = event_publisher

        self._providers: dict[str, IntegrationProvider] = {}
        self._records: dict[str, IntegrationRecord] = {}
        self._feed: list[IntegrationItem] = []
        self._seen_item_ids: set[str] = set()
        self._last_sync_attempt: dict[str, float] = {}
        self._running = False
        self._task: asyncio.Task | None = None

        for provider in (
            EmailImapProvider(),
            GmailApiProvider(),
            CalendarIcalProvider(),
            GoogleDriveProvider(),
            GoogleContactsProvider(),
            SamMailboxProvider(),
            SocialFeedProvider(),
            CloudStorageProvider(),
            BrowserActivityProvider(),
        ):
            self.register_provider(provider)

        self._load_state()
        self._load_feed()
        self._load_gmail_actions()

    def _load_gmail_actions(self) -> None:
        try:
            raw = json.loads(self._gmail_actions_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._gmail_actions = raw
        except Exception:
            self._gmail_actions = {}

    def _save_gmail_actions(self) -> None:
        try:
            tmp = self._gmail_actions_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._gmail_actions, indent=2), encoding="utf-8")
            tmp.replace(self._gmail_actions_path)
        except Exception as exc:
            logger.warning("Failed to save Gmail action ledger: %r", exc)

    def set_event_publisher(self, publisher: Callable[[str, dict[str, Any]], Any]) -> None:
        self._event_publisher = publisher

    def set_notification_engine(self, engine: Any) -> None:
        self._notifications = engine

    def register_provider(self, provider: IntegrationProvider) -> None:
        self._providers[provider.id] = provider
        if provider.id not in self._records:
            self._records[provider.id] = IntegrationRecord(
                id=provider.id,
                granted_scopes=[],
                sync_interval_seconds=max(60, int(provider.rate_limit_seconds * 2)),
            )

    def _audit(self, action: str, provider_id: str, detail: str = "") -> None:
        try:
            entry = {
                "timestamp": time.time(),
                "category": "integration",
                "action": action,
                "target": provider_id,
                "detail": detail,
            }
            with self._audit_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")
        except Exception:
            pass

    async def _publish(self, kind: str, payload: dict[str, Any]) -> None:
        if self._event_publisher is None:
            return
        try:
            res = self._event_publisher(kind, payload)
            if hasattr(res, "__await__"):
                await res
        except Exception as exc:
            logger.debug("Integration event publish failed: %r", exc)

    def _load_state(self) -> None:
        if not self._state_path.exists():
            return
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for pid, rdata in raw.items():
                    if pid in self._providers and isinstance(rdata, dict):
                        has_creds = self._vault.has_credentials(pid)
                        rec = IntegrationRecord(
                            id=pid,
                            enabled=bool(rdata.get("enabled", False)) and has_creds,
                            connected=bool(rdata.get("connected", False)) and has_creds,
                            status=str(rdata.get("status", "disconnected")) if has_creds else "disconnected",
                            granted_scopes=list(rdata.get("granted_scopes") or []),
                            sync_interval_seconds=int(rdata.get("sync_interval_seconds") or 300),
                            last_sync_at=rdata.get("last_sync_at"),
                            last_error=rdata.get("last_error"),
                            account_label=str(rdata.get("account_label") or ""),
                            items_count=int(rdata.get("items_count") or 0),
                            accessible_data_summary=str(rdata.get("accessible_data_summary") or "Not connected."),
                        )
                        self._records[pid] = rec
        except Exception as exc:
            logger.warning("Failed to load integrations state: %r", exc)

    def _save_state(self) -> None:
        try:
            tmp = self._state_path.with_suffix(".tmp")
            data = {pid: rec.to_dict() for pid, rec in self._records.items()}
            tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            tmp.replace(self._state_path)
        except Exception as exc:
            logger.warning("Failed to save integrations state: %r", exc)

    def _load_feed(self) -> None:
        if not self._feed_path.exists():
            return
        try:
            raw = json.loads(self._feed_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                self._feed = [IntegrationItem(**it) for it in raw[-100:] if isinstance(it, dict) and "id" in it]
                self._seen_item_ids = {it.id for it in self._feed}
        except Exception:
            pass

    def _save_feed(self) -> None:
        try:
            tmp = self._feed_path.with_suffix(".tmp")
            tmp.write_text(json.dumps([it.to_dict() for it in self._feed[-100:]], indent=2), encoding="utf-8")
            tmp.replace(self._feed_path)
        except Exception:
            pass

    def list_integrations(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for pid, provider in self._providers.items():
            rec = self._records[pid]
            out.append({
                "id": provider.id,
                "name": provider.name,
                "category": provider.category,
                "description": provider.description,
                "auth_type": provider.auth_type,
                "auth_instructions": provider.auth_instructions,
                "rate_limit_seconds": provider.rate_limit_seconds,
                "requested_scopes": [s.to_dict() for s in provider.requested_scopes],
                "auth_fields": [f.to_dict() for f in provider.auth_fields],
                "vault_backend": self._vault.backend_name,
                "has_credentials": self._vault.has_credentials(pid),
                "quick_presets": self._quick_presets_for(pid),
                "saved_oauth_client_id": self._saved_google_client_id() if pid in ("gmail", "google_calendar") else "",
                **rec.to_dict(),
            })
        return out

    def _saved_google_client_id(self) -> str:
        try:
            from .oauth2 import load_saved_google_oauth_client
            return load_saved_google_oauth_client().get("client_id", "")
        except Exception:
            return ""

    def _quick_presets_for(self, provider_id: str) -> list[dict[str, Any]]:
        import os
        presets: list[dict[str, Any]] = []
        if provider_id == "email_imap":
            presets = [
                {"label": "Gmail IMAP", "fields": {"host": "imap.gmail.com", "port": "993", "mailbox": "INBOX"}},
                {"label": "Outlook / Office 365", "fields": {"host": "outlook.office365.com", "port": "993", "mailbox": "INBOX"}},
                {"label": "Fastmail", "fields": {"host": "imap.fastmail.com", "port": "993", "mailbox": "INBOX"}},
            ]
        elif provider_id == "social_mastodon_rss":
            presets = [
                {"label": "Hacker News RSS", "fields": {"instance_url": "https://hnrss.org/frontpage"}},
                {"label": "Python Insider RSS", "fields": {"instance_url": "https://blog.python.org/feeds/posts/default"}},
                {"label": "GitHub Blog RSS", "fields": {"instance_url": "https://github.blog/feed/"}},
            ]
        elif provider_id == "cloud_storage":
            home = Path.home()
            candidates = [
                ("OneDrive", home / "OneDrive"),
                ("Desktop", home / "Desktop"),
                ("Documents", home / "Documents"),
                ("SAM Workspace", Path.cwd()),
            ]
            for label, p in candidates:
                if p.exists() and p.is_dir():
                    presets.append({"label": label, "fields": {"folder_path": str(p)}})
        elif provider_id == "browser_activity":
            local_app = Path(os.environ.get("LOCALAPPDATA", ""))
            candidates = [
                ("Microsoft Edge", local_app / "Microsoft" / "Edge" / "User Data" / "Default" / "History"),
                ("Google Chrome", local_app / "Google" / "Chrome" / "User Data" / "Default" / "History"),
                ("Brave Browser", local_app / "BraveSoftware" / "Brave-Browser" / "User Data" / "Default" / "History"),
            ]
            for label, p in candidates:
                if p.exists() and p.is_file():
                    presets.append({"label": label, "fields": {"history_db": str(p)}})
        return presets

    def get_context_summary(self, query: str = "", limit: int = 8) -> list[str]:
        """Return formatted recent integration feed items for cognitive recall."""
        if not self._feed:
            return []
        q_tokens = [t for t in (query or "").lower().split() if len(t) > 2]
        scored: list[tuple[int, IntegrationItem]] = []
        for it in self._feed:
            hay = f"{it.provider_id} {it.category} {it.title} {it.summary} {it.sender}".lower()
            score = sum(1 for tok in q_tokens if tok in hay)
            if it.priority in ("high", "urgent"):
                score += 1
            scored.append((score, it))
        scored.sort(key=lambda pair: (pair[0], pair[1].timestamp), reverse=True)
        out: list[str] = []
        for _, it in scored[:limit]:
            who = f" from {it.sender}" if it.sender else ""
            out.append(f"[Integration:{it.provider_id}] {it.title}{who} — {it.summary[:140]}")
        return out

    def list_feed(self, limit: int = 40) -> list[dict[str, Any]]:
        return [it.to_dict() for it in reversed(self._feed[-limit:])]

    async def connect(
        self,
        provider_id: str,
        credentials: dict[str, Any],
        granted_scopes: list[str] | None = None,
        sync_interval_seconds: int | None = None,
    ) -> dict[str, Any]:
        provider = self._providers.get(provider_id)
        if provider is None:
            raise ValueError(f"Unknown integration provider: {provider_id}")

        await self._publish("activity", {
            "category": "active",
            "module": "integrations",
            "action": f"Validating authorization for {provider.name}",
            "integration": provider.id,
            "status": "processing",
            "timestamp": time.time(),
        })

        account_label = await asyncio.to_thread(provider.validate_credentials, credentials)
        if provider_id == "sam_mailbox":
            from config.sam_config import sam_mailbox_address
            expected = sam_mailbox_address()
            actual = str(account_label or "").strip().lower()
            if expected and actual != expected:
                raise PermissionError(
                    f"SAM's mailbox must be {expected}, but the authorized account is {actual or 'unknown'}. "
                    "Sign in with SAM's own Google account (not the owner's).")
        allowed_ids = {s.id for s in provider.requested_scopes}
        if granted_scopes is None:
            scopes = [s.id for s in provider.requested_scopes if s.required]
        else:
            scopes = [s for s in granted_scopes if s in allowed_ids]

        self._vault.store(provider_id, credentials)
        rec = self._records[provider_id]
        rec.connected = True
        rec.enabled = True
        rec.status = "connected"
        rec.granted_scopes = scopes
        rec.account_label = account_label
        rec.last_error = None
        if sync_interval_seconds is not None:
            rec.sync_interval_seconds = max(int(provider.rate_limit_seconds), int(sync_interval_seconds))
        rec.accessible_data_summary = provider.describe_access(scopes, account_label)
        self._save_state()
        self._audit("connect", provider_id, f"connected account={account_label} scopes={scopes}")

        await self._publish("activity", {
            "category": "completed",
            "module": "integrations",
            "action": f"Connected {provider.name} ({account_label})",
            "integration": provider.id,
            "status": "completed",
            "timestamp": time.time(),
        })
        return self._get_entry(provider_id)

    async def disconnect(self, provider_id: str) -> dict[str, Any]:
        provider = self._providers.get(provider_id)
        if provider is None:
            raise ValueError(f"Unknown integration provider: {provider_id}")
        self._vault.delete(provider_id)
        rec = self._records[provider_id]
        rec.connected = False
        rec.enabled = False
        rec.status = "disconnected"
        rec.granted_scopes = []
        rec.account_label = ""
        rec.last_error = None
        rec.accessible_data_summary = "Disconnected and credentials revoked from DPAPI vault."
        self._save_state()
        self._audit("disconnect", provider_id, "revoked credentials and cleared scopes")

        await self._publish("activity", {
            "category": "completed",
            "module": "integrations",
            "action": f"Revoked & disconnected {provider.name}",
            "integration": provider.id,
            "status": "completed",
            "timestamp": time.time(),
        })
        return self._get_entry(provider_id)

    def update_scopes(self, provider_id: str, granted_scopes: list[str]) -> dict[str, Any]:
        provider = self._providers.get(provider_id)
        if provider is None:
            raise ValueError(f"Unknown integration provider: {provider_id}")
        allowed = {s.id for s in provider.requested_scopes}
        rec = self._records[provider_id]
        rec.granted_scopes = [s for s in granted_scopes if s in allowed]
        rec.accessible_data_summary = provider.describe_access(rec.granted_scopes, rec.account_label)
        self._save_state()
        self._audit("update_scopes", provider_id, f"scopes={rec.granted_scopes}")
        return self._get_entry(provider_id)

    def configure(self, provider_id: str, *, enabled: bool | None = None, sync_interval_seconds: int | None = None) -> dict[str, Any]:
        provider = self._providers.get(provider_id)
        if provider is None:
            raise ValueError(f"Unknown integration provider: {provider_id}")
        rec = self._records[provider_id]
        if enabled is not None:
            rec.enabled = bool(enabled) and rec.connected
        if sync_interval_seconds is not None:
            rec.sync_interval_seconds = max(int(provider.rate_limit_seconds), int(sync_interval_seconds))
        self._save_state()
        return self._get_entry(provider_id)

    def _get_entry(self, provider_id: str) -> dict[str, Any]:
        for entry in self.list_integrations():
            if entry["id"] == provider_id:
                return entry
        raise ValueError(f"Unknown integration provider: {provider_id}")

    async def sync_provider(self, provider_id: str, *, manual: bool = False) -> list[dict[str, Any]]:
        provider = self._providers.get(provider_id)
        if provider is None:
            raise ValueError(f"Unknown integration provider: {provider_id}")
        rec = self._records[provider_id]
        if not rec.connected or not self._vault.has_credentials(provider_id):
            raise RuntimeError(f"Integration '{provider.name}' is not connected.")
        if not rec.granted_scopes:
            rec.last_error = "No scopes granted; sync skipped."
            self._save_state()
            return []

        now = time.time()
        last_attempt = self._last_sync_attempt.get(provider_id, 0.0)
        if not manual and (now - last_attempt) < provider.rate_limit_seconds:
            return []
        self._last_sync_attempt[provider_id] = now

        rec.status = "syncing"
        started = time.perf_counter()
        await self._publish("activity", {
            "category": "monitoring" if not manual else "active",
            "module": "integrations",
            "action": f"Syncing {provider.name}",
            "integration": provider.id,
            "status": "processing",
            "timestamp": time.time(),
        })

        try:
            creds = self._vault.load(provider_id)
            if not creds:
                raise RuntimeError("Stored credentials missing.")
            # Refresh OAuth2 access token automatically if expired/expiring
            expires_at = creds.get("expires_at")
            if expires_at and time.time() >= float(expires_at) - 60.0 and creds.get("refresh_token"):
                from .oauth2 import refresh_oauth_credentials
                refreshed = await asyncio.to_thread(refresh_oauth_credentials, creds)
                if refreshed:
                    creds = refreshed
                    self._vault.store(provider_id, creds)
            fetched = await asyncio.to_thread(provider.sync, creds, list(rec.granted_scopes))
            duration_ms = round((time.perf_counter() - started) * 1000.0, 1)

            new_items: list[IntegrationItem] = []
            for item in fetched:
                if item.id not in self._seen_item_ids:
                    self._seen_item_ids.add(item.id)
                    self._feed.append(item)
                    new_items.append(item)
            if len(self._feed) > 100:
                self._feed = self._feed[-100:]
            if new_items:
                self._save_feed()

            rec.status = "connected"
            rec.last_sync_at = time.time()
            rec.last_error = None
            rec.items_count = len(fetched)
            self._save_state()
            self._audit("sync", provider_id, f"fetched={len(fetched)} new={len(new_items)} duration_ms={duration_ms}")

            await self._publish("activity", {
                "category": "completed",
                "module": "integrations",
                "action": f"Synced {provider.name}: {len(fetched)} items ({len(new_items)} new)",
                "integration": provider.id,
                "status": "completed",
                "duration_ms": duration_ms,
                "timestamp": time.time(),
            })

            for item in new_items:
                await self._publish("intelligence_event", item.to_dict())
                if self._notifications is not None and (item.priority in ("high", "urgent") or item.actionable):
                    await self._notifications.notify(
                        title=item.title,
                        message=item.summary,
                        why=f"Detected via authorized {provider.name} ({item.priority} priority).",
                        source=provider.id,
                        category=provider.category,
                        priority=item.priority,
                        dedup_key=item.id,
                    )
            return [it.to_dict() for it in fetched]
        except Exception as exc:
            duration_ms = round((time.perf_counter() - started) * 1000.0, 1)
            rec.status = "error"
            rec.last_error = str(exc)
            self._save_state()
            self._audit("sync_error", provider_id, str(exc))
            await self._publish("activity", {
                "category": "failed",
                "module": "integrations",
                "action": f"Sync failed for {provider.name}",
                "integration": provider.id,
                "status": "error",
                "duration_ms": duration_ms,
                "error": str(exc),
                "timestamp": time.time(),
            })
            if self._notifications is not None:
                await self._notifications.notify(
                    title=f"{provider.name} sync error",
                    message=str(exc),
                    why="Background synchronization failed; check credentials or network connectivity.",
                    source=provider.id,
                    category="integration",
                    priority="low",
                    dedup_key=f"sync_err:{provider.id}",
                )
            return []

    async def _oauth_credentials_for(self, provider_id: str) -> tuple[IntegrationProvider, dict[str, Any], list[str]]:
        provider = self._providers.get(provider_id)
        if provider is None:
            raise ValueError(f"Unknown integration provider: {provider_id}")
        rec = self._records[provider_id]
        if not rec.connected or not self._vault.has_credentials(provider_id):
            raise RuntimeError(f"Integration '{provider.name}' is not connected.")
        if not rec.granted_scopes:
            raise PermissionError(f"Integration '{provider.name}' has no active scopes.")
        creds = self._vault.load(provider_id)
        if not creds:
            raise RuntimeError(f"Stored credentials for '{provider.name}' are missing.")
        expires_at = creds.get("expires_at")
        if expires_at and time.time() >= float(expires_at) - 60.0 and creds.get("refresh_token"):
            from .oauth2 import refresh_oauth_credentials
            refreshed = await asyncio.to_thread(refresh_oauth_credentials, creds)
            if refreshed:
                creds = refreshed
                self._vault.store(provider_id, creds)
        return provider, creds, list(rec.granted_scopes)

    async def search_gmail(self, query: str, *, max_results: int = 20) -> list[dict[str, Any]]:
        """Run a read-only Gmail search through the authorized Gmail provider."""
        try:
            provider, creds, scopes = await self._oauth_credentials_for("gmail")
            if not isinstance(provider, GmailApiProvider):
                raise RuntimeError("The registered Gmail provider is not a Gmail API provider.")
            return await asyncio.to_thread(
                provider.search_messages,
                creds,
                query,
                max_results=max_results,
                granted_scopes=scopes,
            )
        except GmailReauthorizationRequired as exc:
            self._mark_reauthorization_required("gmail", str(exc))
            raise

    async def read_gmail_thread(self, thread_id: str) -> dict[str, Any]:
        """Read a Gmail thread's metadata and snippets without mutation."""
        try:
            provider, creds, scopes = await self._oauth_credentials_for("gmail")
            if not isinstance(provider, GmailApiProvider):
                raise RuntimeError("The registered Gmail provider is not a Gmail API provider.")
            return await asyncio.to_thread(provider.read_thread, creds, thread_id, granted_scopes=scopes)
        except GmailReauthorizationRequired as exc:
            self._mark_reauthorization_required("gmail", str(exc))
            raise

    # A finished mail action only blocks an identical request for this long. After it, the same
    # text is treated as a new, deliberate request (e.g. a recurring reminder) instead of being
    # silently "replayed" as if it had just been sent.
    _MAIL_REPLAY_WINDOW_S = 900.0

    @staticmethod
    def _gmail_action_key(operation: str, to: str, subject: str, body: str, provider_id: str = "gmail") -> str:
        parts = [operation, to.strip().lower(), subject, body]
        if provider_id != "gmail":
            parts.insert(0, provider_id)  # gmail keys stay identical to the pre-existing ledger
        return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()

    async def _gmail_mutation(self, operation: str, *, to: str, subject: str, body: str,
                              provider_id: str = "gmail") -> dict[str, Any]:
        if not to.strip() or not subject.strip() or not body.strip():
            return {"state": "MISSING_INFORMATION", "operation": operation,
                    "error": "recipient, subject, and body are required"}
        key = self._gmail_action_key(operation, to, subject, body, provider_id)
        prior = self._gmail_actions.get(key)
        if prior:
            pstate = prior.get("state")
            if pstate == "EXECUTING":
                # Cancelled (tool timeout) or crashed mid-flight: the provider may have accepted it.
                prior = {**prior, "state": "UNKNOWN",
                         "error": prior.get("error") or "interrupted while executing; provider outcome unconfirmed"}
                self._gmail_actions[key] = prior
                self._save_gmail_actions()
                pstate = "UNKNOWN"
            fresh = (time.time() - float(prior.get("updated_at") or 0.0)) < self._MAIL_REPLAY_WINDOW_S
            if pstate == "UNKNOWN" or (pstate in {"COMPLETED", "READBACK_VERIFIED", "PROVIDER_ACCEPTED"} and fresh):
                return {**prior, "idempotent_replay": True}
        record = {"operation": operation, "state": "VALIDATING", "action_key": key, "provider_id": provider_id,
                  "to": to, "subject": subject, "body_sha256": hashlib.sha256(body.encode()).hexdigest(),
                  "updated_at": time.time()}
        self._gmail_actions[key] = record
        self._save_gmail_actions()
        try:
            provider, creds, scopes = await self._oauth_credentials_for(provider_id)
            if provider_id == "sam_mailbox":
                if not provider._is_oauth(creds):  # type: ignore[attr-defined]
                    raise RuntimeError(
                        "SAM's mailbox is connected with an app password; verified drafts/sends need "
                        "Google OAuth. Reconnect SAM's mailbox through Google sign-in.")
                required = "sam_mail.draft" if operation == "draft" else "sam_mail.send"
                if required not in scopes:
                    record.update(state="FAILED", error=f"{required} scope is not granted")
                    self._save_gmail_actions()
                    return dict(record)
                provider = GmailApiProvider()
                scopes = ["gmail.compose" if operation == "draft" else "gmail.send"]
            else:
                if not isinstance(provider, GmailApiProvider):
                    raise RuntimeError("The registered Gmail provider is not a Gmail API provider.")
                required = "gmail.compose" if operation == "draft" else "gmail.send"
                if required not in scopes:
                    record.update(state="FAILED", error=f"{required} scope is not granted")
                    self._save_gmail_actions()
                    return dict(record)
            # A per-attempt Message-ID makes timeout reconciliation possible and keeps a deliberate
            # re-send after the replay window from being treated as a duplicate by Gmail.
            message_id = f"<sam-{key[:24]}-{int(time.time())}@localhost>"
            record.update(state="EXECUTING", provider_message_id=message_id, updated_at=time.time())
            self._save_gmail_actions()
            if operation == "draft":
                result = await asyncio.to_thread(provider.create_draft, creds, to=to, subject=subject,
                                                 body=body, message_id=message_id, granted_scopes=scopes)
                record.update(result, state="READBACK_VERIFIED", updated_at=time.time())
            else:
                result = await asyncio.to_thread(provider.send_message, creds, to=to, subject=subject,
                                                 body=body, message_id=message_id, granted_scopes=scopes)
                record.update(result, state="READBACK_VERIFIED", updated_at=time.time())
            record["state"] = "COMPLETED"
        except GmailReauthorizationRequired as exc:
            self._mark_reauthorization_required(provider_id, str(exc))
            record.update(state="FAILED", error=str(exc), updated_at=time.time())
        except asyncio.CancelledError:
            # The tool timeout cancels us while the worker thread may still complete the request.
            if record.get("state") == "EXECUTING":
                record.update(state="UNKNOWN", updated_at=time.time(),
                              error="cancelled (tool timeout) while the provider call was in flight")
            else:
                record.update(state="FAILED", error="cancelled before the provider call started",
                              updated_at=time.time())
            self._gmail_actions[key] = record
            self._save_gmail_actions()
            raise
        except (TimeoutError, asyncio.TimeoutError) as exc:
            # Do not claim failure or success: the ledger is deliberately reconciliable by action key.
            record.update(state="UNKNOWN", error=f"provider timeout: {exc}", updated_at=time.time())
        except urllib.error.URLError as exc:
            if "timed out" in str(exc).lower() or "timeout" in str(exc).lower():
                record.update(state="UNKNOWN", error=f"provider timeout: {exc}", updated_at=time.time())
            else:
                record.update(state="FAILED", error=str(exc), updated_at=time.time())
        except Exception as exc:
            record.update(state="FAILED", error=str(exc), updated_at=time.time())
        self._gmail_actions[key] = record
        self._save_gmail_actions()
        self._audit(f"gmail_{operation}", provider_id, json.dumps({"state": record.get("state"), "action_key": key}))
        return dict(record)

    async def create_gmail_draft(self, *, to: str, subject: str, body: str) -> dict[str, Any]:
        return await self._gmail_mutation("draft", to=to, subject=subject, body=body)

    async def send_gmail(self, *, to: str, subject: str, body: str) -> dict[str, Any]:
        return await self._gmail_mutation("send", to=to, subject=subject, body=body)

    async def reconcile_gmail_action(self, action_key: str) -> dict[str, Any]:
        record = self._gmail_actions.get(str(action_key or "").strip())
        if not record:
            return {"state": "FAILED", "error": "action key was not found in the local Gmail ledger"}
        if record.get("state") not in {"UNKNOWN", "EXECUTING"}:
            return dict(record)
        try:
            pid = str(record.get("provider_id") or "gmail")
            provider, creds, scopes = await self._oauth_credentials_for(pid)
            if pid == "sam_mailbox":
                provider, scopes = GmailApiProvider(), ["gmail.readonly"]
            elif not isinstance(provider, GmailApiProvider):
                raise RuntimeError("The registered Gmail provider is not a Gmail API provider.")
            message_id = str(record.get("provider_message_id") or "")
            if not message_id:
                return dict(record)
            found = await asyncio.to_thread(provider.search_messages, creds, f"rfc822msgid:{message_id.strip('<>')}",
                                              max_results=5, granted_scopes=scopes)
            match = next((m for m in found if m.get("id")), None)
            if match:
                record.update(state="COMPLETED", message_id=str(match["id"]),
                              reconciliation="provider search readback", updated_at=time.time())
                self._gmail_actions[action_key] = record
                self._save_gmail_actions()
            return dict(record)
        except Exception as exc:
            return {**record, "state": "UNKNOWN", "reconciliation_error": str(exc)}

    def _mark_reauthorization_required(self, provider_id: str, detail: str) -> None:
        rec = self._records.get(provider_id)
        if rec is None:
            return
        rec.status = "reauth_required"
        rec.last_error = detail
        self._save_state()

    async def _run_google_op(self, provider_id: str, op_name: str, fn: Callable[..., Any]) -> Any:
        provider, creds, scopes = await self._oauth_credentials_for(provider_id)
        try:
            result = await asyncio.to_thread(fn, provider, creds, scopes)
            self._audit(op_name, provider_id, "ok")
            return result
        except GmailReauthorizationRequired as exc:
            self._mark_reauthorization_required(provider_id, str(exc))
            self._audit(f"{op_name}_reauth_required", provider_id, str(exc))
            raise
        except Exception as exc:
            self._audit(f"{op_name}_error", provider_id, str(exc))
            raise

    async def list_calendar_events(
        self, *, time_min: str | None = None, time_max: str | None = None, max_results: int = 15
    ) -> list[dict[str, Any]]:
        return await self._run_google_op(
            "google_calendar",
            "calendar_list_events",
            lambda p, c, s: p.list_events(c, time_min=time_min, time_max=time_max, max_results=max_results, granted_scopes=s),
        )

    async def create_calendar_event(
        self,
        *,
        summary: str,
        start_iso: str,
        end_iso: str,
        description: str = "",
        location: str = "",
        attendees: list[str] | None = None,
    ) -> dict[str, Any]:
        return await self._run_google_op(
            "google_calendar",
            "calendar_create_event",
            lambda p, c, s: p.create_event(
                c,
                summary=summary,
                start_iso=start_iso,
                end_iso=end_iso,
                description=description,
                location=location,
                attendees=attendees,
                granted_scopes=s,
            ),
        )

    async def delete_calendar_event(self, *, event_id: str) -> dict[str, Any]:
        return await self._run_google_op(
            "google_calendar",
            "calendar_delete_event",
            lambda p, c, s: p.delete_event(c, event_id=event_id, granted_scopes=s),
        )

    async def search_drive_files(self, query: str = "", *, max_results: int = 15) -> list[dict[str, Any]]:
        return await self._run_google_op(
            "google_drive",
            "drive_search",
            lambda p, c, s: p.search_files(c, query, max_results=max_results, granted_scopes=s),
        )

    async def read_drive_file(self, file_id: str) -> dict[str, Any]:
        return await self._run_google_op(
            "google_drive",
            "drive_read",
            lambda p, c, s: p.read_file_text(c, file_id, granted_scopes=s),
        )

    async def upload_drive_file(
        self, *, local_path: str, name: str = "", mime_type: str = "application/octet-stream"
    ) -> dict[str, Any]:
        return await self._run_google_op(
            "google_drive",
            "drive_upload",
            lambda p, c, s: p.upload_file(c, local_path=local_path, name=name, mime_type=mime_type, granted_scopes=s),
        )

    async def search_contacts(self, query: str, *, max_results: int = 15) -> list[dict[str, Any]]:
        return await self._run_google_op(
            "google_contacts",
            "contacts_search",
            lambda p, c, s: p.search_contacts(c, query, max_results=max_results, granted_scopes=s),
        )

    async def search_sam_mail(self, query: str = "", *, max_results: int = 15) -> list[dict[str, Any]]:
        return await self._run_google_op(
            "sam_mailbox",
            "sam_mail_search",
            lambda p, c, s: p.search_messages(c, query, max_results=max_results, granted_scopes=s),
        )

    def _sam_mailbox_is_oauth(self) -> bool:
        try:
            creds = self._vault.load("sam_mailbox") or {}
        except Exception:
            return False
        return bool(str(creds.get("oauth_token") or creds.get("access_token") or "").strip())

    async def create_sam_mail_draft(self, *, to: str, subject: str, body: str) -> dict[str, Any]:
        """Create a verified draft in SAM's own mailbox (Google OAuth only), through the shared ledger."""
        return await self._gmail_mutation("draft", to=to, subject=subject, body=body, provider_id="sam_mailbox")

    async def send_sam_mail(self, *, to: str, subject: str, body: str) -> dict[str, Any]:
        if self._sam_mailbox_is_oauth():
            # Same ledger, replay window and readback verification as gmail.send; no duplicate sends.
            return await self._gmail_mutation("send", to=to, subject=subject, body=body, provider_id="sam_mailbox")
        return await self._run_google_op(
            "sam_mailbox",
            "sam_mail_send",
            lambda p, c, s: p.send_message(c, to=to, subject=subject, body=body, granted_scopes=s),
        )

    async def start_oauth_flow(
        self,
        provider_id: str,
        config: dict[str, Any],
        *,
        granted_scopes: list[str] | None = None,
        sync_interval_seconds: int | None = None,
        open_browser: bool = True,
        timeout_seconds: float = 180.0,
    ) -> tuple[dict[str, Any], asyncio.Future[dict[str, Any]]]:
        """Start an interactive OAuth2 PKCE + loopback callback flow."""
        is_workspace = provider_id == "google_workspace"
        provider = self._providers.get(provider_id)
        if not is_workspace and provider is None:
            raise ValueError(f"Unknown integration provider: {provider_id}")
        display_name = "Google Workspace (All Services)" if is_workspace else provider.name

        import secrets
        import webbrowser
        from .oauth2 import (
            exchange_code_for_tokens,
            prepare_oauth_session,
            start_loopback_callback_server,
            wait_for_oauth_callback,
        )

        prev_server = getattr(self, "_active_oauth_server", None)
        if prev_server is not None:
            try:
                prev_server.server_close()
            except Exception:
                pass
            self._active_oauth_server = None
        prev_task = getattr(self, "_active_oauth_task", None)
        if prev_task is not None and not prev_task.done():
            prev_task.cancel()
            self._active_oauth_task = None

        state = secrets.token_urlsafe(24)
        server, redirect_uri, cb_result = start_loopback_callback_server(state)
        self._active_oauth_server = server
        try:
            session = await asyncio.to_thread(prepare_oauth_session, provider_id, config, redirect_uri, state)
        except Exception:
            server.server_close()
            raise

        await self._publish("activity", {
            "category": "waiting_permission",
            "module": "integrations",
            "action": f"Awaiting browser OAuth2 authorization for {display_name}",
            "integration": provider_id,
            "status": "waiting",
            "timestamp": time.time(),
        })

        if open_browser:
            try:
                webbrowser.open(session.auth_url)
            except Exception as exc:
                logger.warning("Could not open browser automatically: %r", exc)

        async def _complete() -> dict[str, Any]:
            code = await wait_for_oauth_callback(server, cb_result, timeout_seconds=timeout_seconds)
            creds = await asyncio.to_thread(exchange_code_for_tokens, session, code)
            if is_workspace:
                workspace_targets = {
                    "gmail": ["gmail.readonly", "gmail.compose", "gmail.send"],
                    "google_calendar": ["calendar.events.read", "calendar.events.write"],
                    "google_drive": ["drive.read", "drive.write"],
                    "google_contacts": ["contacts.read"],
                }
                last_res: dict[str, Any] = {}
                for pid, scopes in workspace_targets.items():
                    last_res = await self.connect(
                        pid,
                        dict(creds),
                        granted_scopes=scopes,
                        sync_interval_seconds=sync_interval_seconds,
                    )
                return last_res
            return await self.connect(
                provider_id,
                creds,
                granted_scopes=granted_scopes,
                sync_interval_seconds=sync_interval_seconds,
            )

        task = asyncio.create_task(_complete(), name=f"oauth-complete-{provider_id}")
        self._active_oauth_task = task
        return {
            "provider_id": provider_id,
            "auth_url": session.auth_url,
            "redirect_uri": redirect_uri,
        }, task

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._run_loop(), name="sam-integration-sync")

    async def stop(self) -> None:
        self._running = False
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _run_loop(self) -> None:
        while self._running:
            now = time.time()
            for pid, rec in list(self._records.items()):
                if not rec.connected or not rec.enabled:
                    continue
                due = rec.last_sync_at is None or (now - rec.last_sync_at) >= rec.sync_interval_seconds
                if due:
                    await self.sync_provider(pid, manual=False)
            await asyncio.sleep(10.0)
