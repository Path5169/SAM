"""integrations/providers.py

Concrete local-first integration providers for SAM:
1. EmailImapProvider (IMAP4_SSL read-only inbox intelligence)
2. CalendarIcalProvider (iCal .ics feed or Google Calendar OAuth2 bearer token)
3. SocialFeedProvider (Mastodon notifications API or RSS/Atom feed)
4. CloudStorageProvider (Authorized local cloud-sync folder index, read-only)
5. TasksSyncProvider (Authorized local Markdown/JSON task list monitor)
6. BrowserActivityProvider (Authorized Chromium/Edge history reader, opt-in)
"""
from __future__ import annotations

import email
import email.header
import email.utils
import base64
import hashlib
import imaplib
import json
import os
import sqlite3
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .base import AuthFieldSpec, IntegrationItem, IntegrationProvider, ScopeSpec

URGENT_KEYWORDS = ("urgent", "asap", "deadline", "action required", "invoice", "overdue", "security alert", "critical", "failed")


def _decode_mime_header(raw: str | None) -> str:
    if not raw:
        return ""
    parts = email.header.decode_header(raw)
    out: list[str] = []
    for chunk, enc in parts:
        if isinstance(chunk, bytes):
            out.append(chunk.decode(enc or "utf-8", errors="replace"))
        else:
            out.append(str(chunk))
    return "".join(out).strip()


class GmailReauthorizationRequired(PermissionError):
    """Raised when Gmail rejects an access token or scope with 401/403."""

    def __init__(self, status: int) -> None:
        self.status = status
        super().__init__("Gmail authorization is no longer valid; reconnect Gmail in SAM.")


def _classify_text_priority(text: str) -> tuple[str, bool]:
    lower = text.lower()
    if any(k in lower for k in ("urgent", "security alert", "critical", "overdue", "asap")):
        return "urgent", True
    if any(k in lower for k in URGENT_KEYWORDS):
        return "high", True
    return "normal", False


class EmailImapProvider(IntegrationProvider):
    id = "email_imap"
    name = "Email Intelligence (IMAP)"
    category = "email"
    description = "Monitors an authorized IMAP inbox (Gmail, Outlook, Fastmail) read-only for urgent requests, deadlines, and actionable summaries."
    auth_type = "imap_app_password"
    auth_instructions = "Use an IMAP host (e.g. imap.gmail.com) and an App Password. SAM opens the mailbox read-only and encrypts credentials with Windows DPAPI."
    rate_limit_seconds = 60.0
    requested_scopes = (
        ScopeSpec("email.read_headers", "Read Headers & Subjects", "Inspect sender, subject, and timestamp of recent messages.", required=True),
        ScopeSpec("email.read_body_preview", "Read Text Snippets", "Read short plain-text previews to detect deadlines and action items.", required=False, sensitive=True),
    )
    auth_fields = (
        AuthFieldSpec("host", "IMAP Host", default="imap.gmail.com", placeholder="imap.gmail.com"),
        AuthFieldSpec("port", "IMAP Port", default="993", placeholder="993"),
        AuthFieldSpec("username", "Email Address", placeholder="you@example.com"),
        AuthFieldSpec("password", "App Password", secret=True, placeholder="16-char app password"),
        AuthFieldSpec("mailbox", "Mailbox Folder", required=False, default="INBOX", placeholder="INBOX"),
    )

    def validate_credentials(self, credentials: dict[str, Any]) -> str:
        host = str(credentials.get("host") or "").strip()
        port = int(credentials.get("port") or 993)
        username = str(credentials.get("username") or "").strip()
        password = str(credentials.get("password") or "")
        if not host or not username or not password:
            raise ValueError("IMAP host, username, and app password are required.")
        with imaplib.IMAP4_SSL(host, port, timeout=10) as client:
            client.login(username, password)
            client.select(str(credentials.get("mailbox") or "INBOX"), readonly=True)
        return username

    def sync(self, credentials: dict[str, Any], granted_scopes: list[str]) -> list[IntegrationItem]:
        if "email.read_headers" not in granted_scopes:
            return []
        host = str(credentials["host"]).strip()
        port = int(credentials.get("port") or 993)
        username = str(credentials["username"]).strip()
        password = str(credentials["password"])
        mailbox = str(credentials.get("mailbox") or "INBOX")
        read_body = "email.read_body_preview" in granted_scopes

        items: list[IntegrationItem] = []
        with imaplib.IMAP4_SSL(host, port, timeout=15) as client:
            client.login(username, password)
            client.select(mailbox, readonly=True)
            status, data = client.search(None, "ALL")
            if status != "OK" or not data or not data[0]:
                return []
            msg_ids = data[0].split()[-10:]
            fetch_spec = "(RFC822.HEADER)" if not read_body else "(RFC822)"
            for msg_id in reversed(msg_ids):
                f_status, msg_data = client.fetch(msg_id, fetch_spec)
                if f_status != "OK" or not msg_data or not isinstance(msg_data[0], tuple):
                    continue
                msg = email.message_from_bytes(msg_data[0][1])
                subject = _decode_mime_header(msg.get("Subject")) or "(No Subject)"
                sender = _decode_mime_header(msg.get("From"))
                date_str = msg.get("Date")
                ts = time.time()
                if date_str:
                    try:
                        ts = email.utils.parsedate_to_datetime(date_str).timestamp()
                    except Exception:
                        pass
                preview = ""
                if read_body:
                    if msg.is_multipart():
                        for part in msg.walk():
                            if part.get_content_type() == "text/plain" and not part.get("Content-Disposition"):
                                payload = part.get_payload(decode=True)
                                if payload:
                                    preview = payload.decode(part.get_content_charset() or "utf-8", errors="replace")[:260].strip()
                                    break
                    else:
                        payload = msg.get_payload(decode=True)
                        if payload:
                            preview = payload.decode(msg.get_content_charset() or "utf-8", errors="replace")[:260].strip()
                prio, actionable = _classify_text_priority(f"{subject} {preview}")
                uid = hashlib.sha1(f"{username}:{msg_id.decode()}:{subject}".encode()).hexdigest()[:12]
                items.append(IntegrationItem(
                    id=f"mail-{uid}",
                    provider_id=self.id,
                    category=self.category,
                    title=subject,
                    summary=preview or f"Email from {sender}",
                    sender=sender,
                    timestamp=ts,
                    priority=prio,
                    actionable=actionable,
                    raw_preview=preview,
                ))
        return items


class GmailApiProvider(IntegrationProvider):
    id = "gmail"
    name = "Gmail (Google OAuth2 API)"
    category = "email"
    description = "Connects via Google OAuth2 PKCE to read Gmail and perform explicitly authorized, readback-verified draft/send actions."
    auth_type = "oauth2_pkce"
    auth_instructions = "Use OAuth2 Browser Flow (PKCE) with a Google OAuth2 Client ID, or paste a valid Gmail OAuth2 access token."
    rate_limit_seconds = 60.0
    requested_scopes = (
        ScopeSpec("gmail.readonly", "Read & Search Gmail", "Read message subjects, senders, and snippets via Gmail REST API.", required=True),
        ScopeSpec("gmail.compose", "Create Gmail Drafts", "Create and verify drafts in Gmail.", required=False, sensitive=True),
        ScopeSpec("gmail.send", "Send Gmail Messages", "Send and verify messages through Gmail.", required=False, sensitive=True),
    )
    auth_fields = (
        AuthFieldSpec("oauth_token", "Gmail OAuth2 Access Token", secret=True, placeholder="ya29...."),
        AuthFieldSpec("query", "Inbox Filter Query", required=False, default="in:inbox", placeholder="in:inbox is:unread"),
    )

    def validate_credentials(self, credentials: dict[str, Any]) -> str:
        token = str(credentials.get("oauth_token") or credentials.get("access_token") or "").strip()
        if not token:
            raise ValueError("Gmail OAuth2 access token is required.")
        req = urllib.request.Request(
            "https://gmail.googleapis.com/gmail/v1/users/me/profile",
            headers={"Authorization": f"Bearer {token}", "User-Agent": "SAM-OS/1.0"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            prof = json.loads(resp.read().decode("utf-8"))
            return str(prof.get("emailAddress") or "Gmail Account")

    @staticmethod
    def _token(credentials: dict[str, Any]) -> str:
        token = str(credentials.get("oauth_token") or credentials.get("access_token") or "").strip()
        if not token:
            raise ValueError("Gmail OAuth2 access token is required.")
        return token

    @classmethod
    def _get_json(cls, token: str, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        query = urllib.parse.urlencode(params or {}, doseq=True)
        url = f"https://gmail.googleapis.com/gmail/v1/users/me/{path.lstrip('/')}"
        if query:
            url = f"{url}?{query}"
        req = urllib.request.Request(
            url,
            headers={"Authorization": f"Bearer {token}", "User-Agent": "SAM-OS/1.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=12) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise GmailReauthorizationRequired(exc.code) from exc
            raise RuntimeError(f"Gmail API request failed with HTTP {exc.code}.") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError("Gmail API request could not reach Google.") from exc
        return data if isinstance(data, dict) else {}

    @classmethod
    def _message_metadata(cls, token: str, message_id: str) -> dict[str, Any]:
        data = cls._get_json(
            token,
            f"messages/{urllib.parse.quote(message_id, safe='')}",
            {"format": "metadata", "metadataHeaders": ["Subject", "From", "Date"]},
        )
        headers = {
            str(h.get("name", "")).lower(): str(h.get("value", ""))
            for h in (data.get("payload") or {}).get("headers", [])
            if isinstance(h, dict) and h.get("name")
        }
        return {
            "id": str(data.get("id") or message_id),
            "thread_id": str(data.get("threadId") or ""),
            "subject": headers.get("subject", "(No Subject)"),
            "from": headers.get("from", ""),
            "date": headers.get("date", ""),
            "snippet": str(data.get("snippet") or ""),
        }

    def search_messages(
        self,
        credentials: dict[str, Any],
        query: str,
        *,
        max_results: int = 20,
        granted_scopes: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Search Gmail with the user's Gmail query syntax, read-only."""
        if granted_scopes is not None and "gmail.readonly" not in granted_scopes:
            raise PermissionError("Gmail read scope is not granted.")
        clean_query = str(query or "").strip()
        if not clean_query:
            raise ValueError("A Gmail search query is required.")
        limit = max(1, min(int(max_results), 50))
        listing = self._get_json(
            self._token(credentials),
            "messages",
            {"maxResults": limit, "q": clean_query},
        )
        token = self._token(credentials)
        return [
            self._message_metadata(token, str(ref["id"]))
            for ref in listing.get("messages", [])[:limit]
            if isinstance(ref, dict) and ref.get("id")
        ]

    def read_thread(
        self,
        credentials: dict[str, Any],
        thread_id: str,
        *,
        granted_scopes: list[str] | None = None,
    ) -> dict[str, Any]:
        """Read a thread's metadata and snippets without mutating Gmail."""
        if granted_scopes is not None and "gmail.readonly" not in granted_scopes:
            raise PermissionError("Gmail read scope is not granted.")
        clean_id = str(thread_id or "").strip()
        if not clean_id:
            raise ValueError("A Gmail thread ID is required.")
        data = self._get_json(
            self._token(credentials),
            f"threads/{urllib.parse.quote(clean_id, safe='')}",
            {"format": "metadata", "metadataHeaders": ["Subject", "From", "Date"]},
        )
        token = self._token(credentials)
        messages = [
            self._message_metadata(token, str(msg["id"]))
            for msg in data.get("messages", [])
            if isinstance(msg, dict) and msg.get("id")
        ]
        return {"id": str(data.get("id") or clean_id), "messages": messages}

    @classmethod
    def _post_json(cls, token: str, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"https://gmail.googleapis.com/gmail/v1/users/me/{path.lstrip('/')}"
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=body, method="POST", headers={
            "Authorization": f"Bearer {token}", "Content-Type": "application/json",
            "User-Agent": "SAM-OS/1.0",
        })
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise GmailReauthorizationRequired(exc.code) from exc
            raise RuntimeError(f"Gmail API request failed with HTTP {exc.code}.") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError("Gmail API request could not reach Google.") from exc
        return data if isinstance(data, dict) else {}

    @staticmethod
    def _raw_message(to: str, subject: str, body: str, message_id: str) -> str:
        from email.message import EmailMessage
        msg = EmailMessage()
        msg["To"] = to
        msg["Subject"] = subject
        msg["Message-ID"] = message_id
        msg["Date"] = email.utils.formatdate(localtime=False, usegmt=True)
        msg.set_content(body)
        return base64.urlsafe_b64encode(msg.as_bytes()).decode("ascii").rstrip("=")

    @classmethod
    def _verify_message(cls, token: str, message_id: str, *, expected_to: str, expected_subject: str,
                        expected_body: str | None = None) -> dict[str, Any]:
        data = cls._get_json(token, f"messages/{urllib.parse.quote(message_id, safe='')}", {"format": "full"})
        headers = {str(h.get("name", "")).lower(): str(h.get("value", ""))
                   for h in (data.get("payload") or {}).get("headers", []) if isinstance(h, dict)}
        verified = (expected_to.lower() in headers.get("to", "").lower()
                    and headers.get("subject", "") == expected_subject)
        result = {"id": str(data.get("id") or message_id), "thread_id": str(data.get("threadId") or ""),
                  "to": headers.get("to", ""), "subject": headers.get("subject", ""),
                  "verified": bool(verified)}
        if expected_body is not None:
            def _parts(payload: dict[str, Any]) -> list[str]:
                out: list[str] = []
                raw = ((payload.get("body") or {}).get("data") if isinstance(payload, dict) else None)
                if raw:
                    try:
                        out.append(base64.urlsafe_b64decode(str(raw) + "=" * (-len(str(raw)) % 4)).decode("utf-8", errors="replace"))
                    except Exception:
                        pass
                for child in payload.get("parts", []) if isinstance(payload, dict) else []:
                    if isinstance(child, dict):
                        out.extend(_parts(child))
                return out
            actual_body = "\n".join(_parts(data.get("payload") or {}))
            result["body_verified"] = expected_body.strip() in actual_body
            result["verified"] = bool(result["verified"] and result["body_verified"])
        return result

    def create_draft(self, credentials: dict[str, Any], *, to: str, subject: str, body: str,
                     message_id: str, granted_scopes: list[str]) -> dict[str, Any]:
        if "gmail.compose" not in granted_scopes:
            raise PermissionError("Gmail draft scope is not granted; reconnect Gmail with draft permission.")
        token = self._token(credentials)
        raw = self._raw_message(to, subject, body, message_id)
        draft = self._post_json(token, "drafts", {"message": {"raw": raw}})
        draft_id = str(draft.get("id") or "")
        message = draft.get("message") or {}
        provider_message_id = str(message.get("id") or "")
        if not draft_id or not provider_message_id:
            raise RuntimeError("Gmail accepted draft request without a valid draft/message ID.")
        readback = self._get_json(token, f"drafts/{urllib.parse.quote(draft_id, safe='')}", {"format": "full"})
        readback_message = readback.get("message") or {}
        verified = self._verify_message(token, str(readback_message.get("id") or provider_message_id),
                                        expected_to=to, expected_subject=subject, expected_body=body)
        if not verified.get("verified"):
            raise RuntimeError("Gmail draft was created but recipient, subject, or body readback did not verify.")
        return {"draft_id": draft_id, "message_id": provider_message_id, "readback": verified}

    def send_message(self, credentials: dict[str, Any], *, to: str, subject: str, body: str,
                     message_id: str, granted_scopes: list[str]) -> dict[str, Any]:
        if "gmail.send" not in granted_scopes:
            raise PermissionError("Gmail send scope is not granted; reconnect Gmail with send permission.")
        token = self._token(credentials)
        raw = self._raw_message(to, subject, body, message_id)
        accepted = self._post_json(token, "messages/send", {"raw": raw})
        provider_id = str(accepted.get("id") or "")
        if not provider_id:
            raise RuntimeError("Gmail send returned no provider message ID; outcome is unknown.")
        verified = self._verify_message(token, provider_id, expected_to=to, expected_subject=subject, expected_body=body)
        if not verified.get("verified"):
            raise RuntimeError("Gmail accepted the send but independent readback did not verify it.")
        return {"message_id": provider_id, "thread_id": str(accepted.get("threadId") or ""), "readback": verified}

    def sync(self, credentials: dict[str, Any], granted_scopes: list[str]) -> list[IntegrationItem]:
        if "gmail.readonly" not in granted_scopes:
            return []
        token = str(credentials.get("oauth_token") or credentials.get("access_token") or "").strip()
        query = urllib.parse.quote(str(credentials.get("query") or "in:inbox"))
        list_url = f"https://gmail.googleapis.com/gmail/v1/users/me/messages?maxResults=8&q={query}"
        req = urllib.request.Request(list_url, headers={"Authorization": f"Bearer {token}"})
        with urllib.request.urlopen(req, timeout=12) as resp:
            listing = json.loads(resp.read().decode("utf-8"))
        items: list[IntegrationItem] = []
        for msg_ref in listing.get("messages", [])[:8]:
            mid = msg_ref.get("id")
            if not mid:
                continue
            m_url = f"https://gmail.googleapis.com/gmail/v1/users/me/messages/{mid}?format=metadata&metadataHeaders=Subject&metadataHeaders=From&metadataHeaders=Date"
            m_req = urllib.request.Request(m_url, headers={"Authorization": f"Bearer {token}"})
            with urllib.request.urlopen(m_req, timeout=10) as m_resp:
                m_data = json.loads(m_resp.read().decode("utf-8"))
            headers = {h["name"].lower(): h["value"] for h in (m_data.get("payload") or {}).get("headers", []) if "name" in h}
            subject = headers.get("subject", "(No Subject)")
            sender = headers.get("from", "")
            date_str = headers.get("date")
            ts = time.time()
            if date_str:
                try:
                    ts = email.utils.parsedate_to_datetime(date_str).timestamp()
                except Exception:
                    pass
            snippet = str(m_data.get("snippet") or "")
            prio, actionable = _classify_text_priority(f"{subject} {snippet}")
            items.append(IntegrationItem(
                id=f"gmail-{mid}",
                provider_id=self.id,
                category=self.category,
                title=subject,
                summary=snippet or f"From {sender}",
                sender=sender,
                timestamp=ts,
                priority=prio,
                actionable=actionable,
                raw_preview=snippet,
            ))
        return items


class CalendarIcalProvider(IntegrationProvider):
    id = "google_calendar"
    name = "Calendar Intelligence (Google / iCal)"
    category = "calendar"
    description = "Tracks upcoming meetings and deadlines from an authorized private iCal (.ics) feed or Google Calendar OAuth2 bearer token."
    auth_type = "oauth2_or_ical"
    auth_instructions = "Provide a private iCal (.ics) URL or a Google Calendar OAuth2 access token. SAM only reads upcoming events."
    rate_limit_seconds = 60.0
    requested_scopes = (
        ScopeSpec("calendar.events.read", "Read Upcoming Events", "Read event titles, start times, and locations.", required=True),
        ScopeSpec("calendar.events.write", "Create & Manage Events", "Create or delete Google Calendar events with verification.", required=False),
    )
    auth_fields = (
        AuthFieldSpec("ical_url", "Private iCal (.ics) URL", secret=True, required=False, placeholder="https://calendar.google.com/calendar/ical/.../basic.ics"),
        AuthFieldSpec("oauth_token", "Google OAuth2 Access Token (optional)", secret=True, required=False, placeholder="ya29...."),
        AuthFieldSpec("account_label", "Calendar Label", required=False, default="Primary Calendar", placeholder="Work / Personal"),
    )

    def validate_credentials(self, credentials: dict[str, Any]) -> str:
        ical_url = str(credentials.get("ical_url") or "").strip()
        oauth_token = str(credentials.get("oauth_token") or "").strip()
        if not ical_url and not oauth_token:
            raise ValueError("Provide either a Private iCal URL or a Google OAuth2 Access Token.")
        if ical_url:
            req = urllib.request.Request(ical_url, headers={"User-Agent": "SAM-CommandCenter/1.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                body = resp.read(256).decode("utf-8", errors="ignore")
                if "BEGIN:VCALENDAR" not in body:
                    raise ValueError("URL did not return a valid VCALENDAR (.ics) feed.")
        else:
            req = urllib.request.Request(
                "https://www.googleapis.com/calendar/v3/calendars/primary/events?maxResults=1",
                headers={"Authorization": f"Bearer {oauth_token}", "User-Agent": "SAM-CommandCenter/1.0"},
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                if resp.status != 200:
                    raise ValueError(f"Google Calendar API returned HTTP {resp.status}")
        return str(credentials.get("account_label") or "Primary Calendar")

    def sync(self, credentials: dict[str, Any], granted_scopes: list[str]) -> list[IntegrationItem]:
        if "calendar.events.read" not in granted_scopes:
            return []
        ical_url = str(credentials.get("ical_url") or "").strip()
        oauth_token = str(credentials.get("oauth_token") or "").strip()
        items: list[IntegrationItem] = []

        if oauth_token:
            now_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
            url = f"https://www.googleapis.com/calendar/v3/calendars/primary/events?maxResults=10&singleEvents=true&orderBy=startTime&timeMin={now_iso}"
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {oauth_token}"})
            with urllib.request.urlopen(req, timeout=12) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            for ev in data.get("items", []):
                summary = ev.get("summary") or "(Untitled Event)"
                start = (ev.get("start") or {}).get("dateTime") or (ev.get("start") or {}).get("date") or ""
                loc = ev.get("location") or ""
                items.append(IntegrationItem(
                    id=f"cal-{ev.get('id', hashlib.sha1(summary.encode()).hexdigest()[:10])}",
                    provider_id=self.id,
                    category=self.category,
                    title=summary,
                    summary=f"Starts: {start}" + (f" • {loc}" if loc else ""),
                    deadline=start,
                    priority="high" if start else "normal",
                    actionable=True,
                ))
            return items

        if ical_url:
            req = urllib.request.Request(ical_url, headers={"User-Agent": "SAM-CommandCenter/1.0"})
            with urllib.request.urlopen(req, timeout=12) as resp:
                text = resp.read().decode("utf-8", errors="replace")
            blocks = text.split("BEGIN:VEVENT")[1:11]
            for blk in blocks:
                ev_text = blk.split("END:VEVENT")[0]
                summary = ""
                dtstart = ""
                location = ""
                for line in ev_text.splitlines():
                    if line.startswith("SUMMARY:"):
                        summary = line.split(":", 1)[1].strip()
                    elif line.startswith("DTSTART"):
                        dtstart = line.split(":", 1)[1].strip()
                    elif line.startswith("LOCATION:"):
                        location = line.split(":", 1)[1].strip()
                if summary:
                    uid = hashlib.sha1(f"{summary}:{dtstart}".encode()).hexdigest()[:10]
                    items.append(IntegrationItem(
                        id=f"cal-{uid}",
                        provider_id=self.id,
                        category=self.category,
                        title=summary,
                        summary=f"Scheduled: {dtstart}" + (f" • {location}" if location else ""),
                        deadline=dtstart or None,
                        priority="normal",
                        actionable=True,
                    ))
        return items

    def _cal_request(self, token: str, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"https://www.googleapis.com/calendar/v3/{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=12) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise GmailReauthorizationRequired(f"Google Calendar authorization rejected (HTTP {exc.code}).") from exc
            raise

    def list_events(
        self,
        credentials: dict[str, Any],
        *,
        time_min: str | None = None,
        time_max: str | None = None,
        max_results: int = 15,
        granted_scopes: list[str],
    ) -> list[dict[str, Any]]:
        if "calendar.events.read" not in granted_scopes:
            raise PermissionError("Google Calendar read scope is not granted.")
        token = str(credentials.get("oauth_token") or credentials.get("access_token") or "").strip()
        if not token:
            raise ValueError("Google Calendar OAuth2 token is required for event queries.")
        t_min = time_min or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        qs: dict[str, Any] = {
            "maxResults": max(1, min(int(max_results), 50)),
            "singleEvents": "true",
            "orderBy": "startTime",
            "timeMin": t_min,
        }
        if time_max:
            qs["timeMax"] = time_max
        data = self._cal_request(token, "GET", f"calendars/primary/events?{urllib.parse.urlencode(qs)}")
        return [
            {
                "id": str(ev.get("id") or ""),
                "summary": str(ev.get("summary") or "(Untitled Event)"),
                "start": (ev.get("start") or {}).get("dateTime") or (ev.get("start") or {}).get("date") or "",
                "end": (ev.get("end") or {}).get("dateTime") or (ev.get("end") or {}).get("date") or "",
                "location": str(ev.get("location") or ""),
                "html_link": str(ev.get("htmlLink") or ""),
            }
            for ev in data.get("items", [])
        ]

    def create_event(
        self,
        credentials: dict[str, Any],
        *,
        summary: str,
        start_iso: str,
        end_iso: str,
        description: str = "",
        location: str = "",
        attendees: list[str] | None = None,
        granted_scopes: list[str],
    ) -> dict[str, Any]:
        if "calendar.events.write" not in granted_scopes:
            raise PermissionError("Google Calendar write scope is not granted; enable calendar.events.write.")
        token = str(credentials.get("oauth_token") or credentials.get("access_token") or "").strip()
        if not token:
            raise ValueError("Google Calendar OAuth2 token is required to create events.")
        payload: dict[str, Any] = {
            "summary": summary,
            "start": {"dateTime": start_iso} if "T" in start_iso else {"date": start_iso},
            "end": {"dateTime": end_iso} if "T" in end_iso else {"date": end_iso},
        }
        if description:
            payload["description"] = description
        if location:
            payload["location"] = location
        if attendees:
            payload["attendees"] = [{"email": a.strip()} for a in attendees if a and a.strip()]
        created = self._cal_request(token, "POST", "calendars/primary/events", payload)
        event_id = str(created.get("id") or "")
        if not event_id:
            raise RuntimeError("Google Calendar accepted create request without returning an event ID.")
        readback = self._cal_request(token, "GET", f"calendars/primary/events/{urllib.parse.quote(event_id, safe='')}")
        if str(readback.get("id") or "") != event_id or str(readback.get("summary") or "") != summary:
            raise RuntimeError("Google Calendar event creation could not be verified on readback.")
        return {
            "id": event_id,
            "summary": str(readback.get("summary") or ""),
            "start": (readback.get("start") or {}).get("dateTime") or (readback.get("start") or {}).get("date") or "",
            "end": (readback.get("end") or {}).get("dateTime") or (readback.get("end") or {}).get("date") or "",
            "html_link": str(readback.get("htmlLink") or ""),
            "verified": True,
        }

    def delete_event(
        self,
        credentials: dict[str, Any],
        *,
        event_id: str,
        granted_scopes: list[str],
    ) -> dict[str, Any]:
        if "calendar.events.write" not in granted_scopes:
            raise PermissionError("Google Calendar write scope is not granted; enable calendar.events.write.")
        token = str(credentials.get("oauth_token") or credentials.get("access_token") or "").strip()
        if not token:
            raise ValueError("Google Calendar OAuth2 token is required to delete events.")
        eid = urllib.parse.quote(event_id, safe="")
        self._cal_request(token, "DELETE", f"calendars/primary/events/{eid}")
        verified = False
        try:
            rb = self._cal_request(token, "GET", f"calendars/primary/events/{eid}")
            verified = str(rb.get("status") or "").lower() == "cancelled"
        except urllib.error.HTTPError as exc:
            verified = exc.code in (404, 410)
        return {"id": event_id, "deleted": verified, "verified": verified}


class SocialFeedProvider(IntegrationProvider):
    id = "social_mastodon_rss"
    name = "Social & Mentions (Mastodon / RSS)"
    category = "social"
    description = "Monitors authorized Mastodon notifications/mentions or RSS/Atom feeds for relevant updates."
    auth_type = "token_or_rss"
    auth_instructions = "Provide a Mastodon instance URL + read:notifications token, or an RSS/Atom feed URL."
    rate_limit_seconds = 90.0
    requested_scopes = (
        ScopeSpec("social.notifications.read", "Read Mentions & Notifications", "Read incoming mentions, replies, and feed updates.", required=True),
    )
    auth_fields = (
        AuthFieldSpec("instance_url", "Mastodon Instance or RSS URL", placeholder="https://mastodon.social or https://example.com/feed.xml"),
        AuthFieldSpec("access_token", "Mastodon Access Token (if Mastodon)", secret=True, required=False, placeholder="Optional for RSS feeds"),
    )

    def validate_credentials(self, credentials: dict[str, Any]) -> str:
        url = str(credentials.get("instance_url") or "").strip().rstrip("/")
        token = str(credentials.get("access_token") or "").strip()
        if not url:
            raise ValueError("Instance URL or RSS feed URL is required.")
        if token:
            req = urllib.request.Request(f"{url}/api/v1/accounts/verify_credentials", headers={"Authorization": f"Bearer {token}"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                acct = json.loads(resp.read().decode("utf-8"))
                return f"@{acct.get('username', 'user')}@{url.replace('https://', '')}"
        req = urllib.request.Request(url, headers={"User-Agent": "SAM-CommandCenter/1.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            if resp.status >= 400:
                raise ValueError(f"Feed returned HTTP {resp.status}")
        return url

    def sync(self, credentials: dict[str, Any], granted_scopes: list[str]) -> list[IntegrationItem]:
        if "social.notifications.read" not in granted_scopes:
            return []
        url = str(credentials["instance_url"]).strip().rstrip("/")
        token = str(credentials.get("access_token") or "").strip()
        items: list[IntegrationItem] = []

        if token:
            req = urllib.request.Request(f"{url}/api/v1/notifications?limit=10", headers={"Authorization": f"Bearer {token}"})
            with urllib.request.urlopen(req, timeout=12) as resp:
                notifs = json.loads(resp.read().decode("utf-8"))
            for n in notifs:
                acct = (n.get("account") or {}).get("acct", "unknown")
                ntype = n.get("type", "update")
                status_obj = n.get("status") or {}
                content = str(status_obj.get("content") or f"{ntype} from @{acct}")[:200]
                items.append(IntegrationItem(
                    id=f"soc-{n.get('id', hashlib.sha1(content.encode()).hexdigest()[:10])}",
                    provider_id=self.id,
                    category=self.category,
                    title=f"Mastodon {ntype} from @{acct}",
                    summary=content,
                    sender=f"@{acct}",
                    priority="high" if ntype == "mention" else "normal",
                    actionable=ntype == "mention",
                ))
            return items

        req = urllib.request.Request(url, headers={"User-Agent": "SAM-CommandCenter/1.0"})
        with urllib.request.urlopen(req, timeout=12) as resp:
            xml_bytes = resp.read()
        root = ET.fromstring(xml_bytes)
        for entry in (root.findall(".//item") or root.findall(".//{http://www.w3.org/2005/Atom}entry"))[:8]:
            title_el = entry.find("title")
            if title_el is None:
                title_el = entry.find("{http://www.w3.org/2005/Atom}title")
            title = (title_el.text or "Feed Update").strip() if title_el is not None else "Feed Update"
            uid = hashlib.sha1(f"{url}:{title}".encode()).hexdigest()[:10]
            items.append(IntegrationItem(
                id=f"rss-{uid}",
                provider_id=self.id,
                category=self.category,
                title=title,
                summary=f"Source: {url}",
                sender=url,
                priority="normal",
            ))
        return items


class CloudStorageProvider(IntegrationProvider):
    id = "cloud_storage"
    name = "Cloud Storage Folder (Local Sync)"
    category = "storage"
    description = "Indexes an explicitly authorized local cloud-sync directory (OneDrive, Google Drive, Dropbox) read-only for recent updates."
    auth_type = "local_folder"
    auth_instructions = "Specify a local folder path you authorize SAM to inspect read-only."
    rate_limit_seconds = 30.0
    requested_scopes = (
        ScopeSpec("storage.metadata.read", "Read File Metadata", "List recently modified file names and timestamps in the authorized folder.", required=True),
    )
    auth_fields = (
        AuthFieldSpec("folder_path", "Authorized Folder Path", placeholder="C:\\Users\\PARTH\\OneDrive"),
    )

    def validate_credentials(self, credentials: dict[str, Any]) -> str:
        folder = Path(str(credentials.get("folder_path") or "").strip())
        if not folder.exists() or not folder.is_dir():
            raise ValueError(f"Directory does not exist: {folder}")
        return str(folder)

    def sync(self, credentials: dict[str, Any], granted_scopes: list[str]) -> list[IntegrationItem]:
        if "storage.metadata.read" not in granted_scopes:
            return []
        folder = Path(str(credentials["folder_path"]).strip())
        if not folder.exists():
            raise FileNotFoundError(f"Authorized folder unavailable: {folder}")
        files = []
        for entry in folder.iterdir():
            if entry.is_file():
                files.append((entry.stat().st_mtime, entry))
        files.sort(reverse=True)
        items: list[IntegrationItem] = []
        for mtime, p in files[:8]:
            uid = hashlib.sha1(str(p).encode()).hexdigest()[:10]
            items.append(IntegrationItem(
                id=f"fs-{uid}",
                provider_id=self.id,
                category=self.category,
                title=f"File tracked: {p.name}",
                summary=f"{p.stat().st_size} bytes in {folder.name}",
                timestamp=mtime,
                priority="low",
            ))
        return items


class BrowserActivityProvider(IntegrationProvider):
    id = "browser_activity"
    name = "Browser Activity (Local Edge / Chrome)"
    category = "browser"
    description = "Opt-in read-only inspection of recent local browser history for contextual awareness."
    auth_type = "local_browser"
    auth_instructions = "Explicitly authorize a Chromium/Edge History SQLite path. Off by default; never reads without permission."
    rate_limit_seconds = 120.0
    requested_scopes = (
        ScopeSpec("browser.history.read", "Read Recent Titles & URLs", "Read the 10 most recent page titles from the authorized browser profile.", required=True, sensitive=True),
    )
    auth_fields = (
        AuthFieldSpec("history_db", "Browser History DB Path", placeholder=os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\Edge\User Data\Default\History")),
    )

    def validate_credentials(self, credentials: dict[str, Any]) -> str:
        db_path = Path(str(credentials.get("history_db") or "").strip())
        if not db_path.exists() or not db_path.is_file():
            raise ValueError(f"Browser History DB not found: {db_path}")
        return db_path.parent.name

    def sync(self, credentials: dict[str, Any], granted_scopes: list[str]) -> list[IntegrationItem]:
        if "browser.history.read" not in granted_scopes:
            return []
        db_path = Path(str(credentials["history_db"]).strip())
        with tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            tmp_path.write_bytes(db_path.read_bytes())
            conn = sqlite3.connect(str(tmp_path))
            try:
                rows = conn.execute(
                    "SELECT url, title, last_visit_time FROM urls ORDER BY last_visit_time DESC LIMIT 8"
                ).fetchall()
            finally:
                conn.close()
        finally:
            tmp_path.unlink(missing_ok=True)
        items: list[IntegrationItem] = []
        for url, title, _ in rows:
            uid = hashlib.sha1(str(url).encode()).hexdigest()[:10]
            items.append(IntegrationItem(
                id=f"web-{uid}",
                provider_id=self.id,
                category=self.category,
                title=title or url,
                summary=str(url)[:120],
                priority="low",
            ))
        return items


class GoogleDriveProvider(IntegrationProvider):
    id = "google_drive"
    name = "Google Drive"
    category = "storage"
    description = "Search, read, and upload files in Google Drive with least-privilege scopes and readback verification."
    auth_type = "oauth2"
    auth_instructions = "Authorize Google Drive via OAuth2 PKCE (drive.readonly + drive.file)."
    rate_limit_seconds = 45.0
    requested_scopes = (
        ScopeSpec("drive.read", "Read Drive Files", "Search and read authorized Google Drive files.", required=True),
        ScopeSpec("drive.write", "Upload Drive Files", "Upload new files created by SAM to Google Drive.", required=False),
    )
    auth_fields = (
        AuthFieldSpec("oauth_token", "Google OAuth2 Access Token", secret=True, required=False, placeholder="ya29...."),
        AuthFieldSpec("account_label", "Drive Account", required=False, default="Google Drive"),
    )

    def _token(self, credentials: dict[str, Any]) -> str:
        tok = str(credentials.get("oauth_token") or credentials.get("access_token") or "").strip()
        if not tok:
            raise ValueError("Google Drive OAuth2 access token is required.")
        return tok

    def _get_json(self, token: str, url: str) -> dict[str, Any]:
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}", "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise GmailReauthorizationRequired(f"Google Drive authorization rejected (HTTP {exc.code}).") from exc
            raise

    def validate_credentials(self, credentials: dict[str, Any]) -> str:
        token = self._token(credentials)
        about = self._get_json(token, "https://www.googleapis.com/drive/v3/about?fields=user(emailAddress,displayName)")
        user = about.get("user") or {}
        return str(user.get("emailAddress") or user.get("displayName") or credentials.get("account_label") or "Google Drive")

    def sync(self, credentials: dict[str, Any], granted_scopes: list[str]) -> list[IntegrationItem]:
        if "drive.read" not in granted_scopes:
            return []
        files = self.search_files(credentials, "", max_results=8, granted_scopes=granted_scopes)
        return [
            IntegrationItem(
                id=f"gdrive-{f['id']}",
                provider_id=self.id,
                category=self.category,
                title=f["name"],
                summary=f"{f['mime_type']} • modified {f.get('modified_time', '')}",
                priority="low",
                actionable=False,
            )
            for f in files
        ]

    def search_files(
        self,
        credentials: dict[str, Any],
        query: str = "",
        *,
        max_results: int = 15,
        granted_scopes: list[str],
    ) -> list[dict[str, Any]]:
        if "drive.read" not in granted_scopes:
            raise PermissionError("Google Drive read scope is not granted.")
        token = self._token(credentials)
        q_clauses = ["trashed = false"]
        clean_q = (query or "").strip().replace("'", "\\'")
        if clean_q:
            q_clauses.append(f"name contains '{clean_q}'")
        qs = urllib.parse.urlencode({
            "q": " and ".join(q_clauses),
            "pageSize": max(1, min(int(max_results), 50)),
            "fields": "files(id,name,mimeType,modifiedTime,size,webViewLink)",
            "orderBy": "modifiedTime desc",
        })
        data = self._get_json(token, f"https://www.googleapis.com/drive/v3/files?{qs}")
        return [
            {
                "id": str(f.get("id") or ""),
                "name": str(f.get("name") or ""),
                "mime_type": str(f.get("mimeType") or ""),
                "modified_time": str(f.get("modifiedTime") or ""),
                "size": int(f["size"]) if f.get("size") else None,
                "web_view_link": str(f.get("webViewLink") or ""),
            }
            for f in data.get("files", [])
        ]

    def read_file_text(
        self,
        credentials: dict[str, Any],
        file_id: str,
        *,
        granted_scopes: list[str],
        max_bytes: int = 65536,
    ) -> dict[str, Any]:
        if "drive.read" not in granted_scopes:
            raise PermissionError("Google Drive read scope is not granted.")
        token = self._token(credentials)
        fid = urllib.parse.quote(file_id, safe="")
        meta = self._get_json(token, f"https://www.googleapis.com/drive/v3/files/{fid}?fields=id,name,mimeType,size")
        mime = str(meta.get("mimeType") or "")
        if mime.startswith("application/vnd.google-apps."):
            dl_url = f"https://www.googleapis.com/drive/v3/files/{fid}/export?mimeType=text%2Fplain"
        else:
            dl_url = f"https://www.googleapis.com/drive/v3/files/{fid}?alt=media"
        req = urllib.request.Request(dl_url, headers={"Authorization": f"Bearer {token}"})
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                raw = resp.read(max_bytes)
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise GmailReauthorizationRequired(f"Google Drive authorization rejected (HTTP {exc.code}).") from exc
            raise
        return {
            "id": str(meta.get("id") or file_id),
            "name": str(meta.get("name") or ""),
            "mime_type": mime,
            "content": raw.decode("utf-8", errors="replace"),
        }

    def upload_file(
        self,
        credentials: dict[str, Any],
        *,
        local_path: str,
        name: str = "",
        mime_type: str = "application/octet-stream",
        granted_scopes: list[str],
    ) -> dict[str, Any]:
        if "drive.write" not in granted_scopes:
            raise PermissionError("Google Drive write scope is not granted; enable drive.write.")
        token = self._token(credentials)
        p = Path(local_path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Local file not found: {p}")
        target_name = (name or p.name).strip()
        file_bytes = p.read_bytes()
        boundary = f"sam-drive-{hashlib.sha1(target_name.encode()).hexdigest()[:12]}"
        meta_part = json.dumps({"name": target_name}).encode("utf-8")
        body = (
            f"--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n".encode("utf-8")
            + meta_part
            + f"\r\n--{boundary}\r\nContent-Type: {mime_type}\r\n\r\n".encode("utf-8")
            + file_bytes
            + f"\r\n--{boundary}--\r\n".encode("utf-8")
        )
        req = urllib.request.Request(
            "https://www.googleapis.com/upload/drive/v3/files?uploadType=multipart&fields=id,name,size,webViewLink",
            data=body,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": f"multipart/related; boundary={boundary}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                uploaded = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise GmailReauthorizationRequired(f"Google Drive authorization rejected (HTTP {exc.code}).") from exc
            raise
        file_id = str(uploaded.get("id") or "")
        if not file_id:
            raise RuntimeError("Google Drive upload returned no file ID.")
        readback = self._get_json(
            token,
            f"https://www.googleapis.com/drive/v3/files/{urllib.parse.quote(file_id, safe='')}?fields=id,name,size,webViewLink",
        )
        verified = str(readback.get("id") or "") == file_id and str(readback.get("name") or "") == target_name
        if not verified:
            raise RuntimeError("Google Drive upload could not be verified on readback.")
        return {
            "id": file_id,
            "name": str(readback.get("name") or target_name),
            "size": int(readback.get("size") or len(file_bytes)),
            "web_view_link": str(readback.get("webViewLink") or ""),
            "verified": True,
        }


class GoogleContactsProvider(IntegrationProvider):
    id = "google_contacts"
    name = "Google Contacts"
    category = "contacts"
    description = "Read-only Google Contacts lookup via the official Google People API."
    auth_type = "oauth2"
    auth_instructions = "Authorize Google Contacts via OAuth2 PKCE (contacts.readonly)."
    rate_limit_seconds = 120.0
    requested_scopes = (
        ScopeSpec("contacts.read", "Read Google Contacts", "Look up contact names, emails, and phone numbers.", required=True),
    )
    auth_fields = (
        AuthFieldSpec("oauth_token", "Google OAuth2 Access Token", secret=True, required=False, placeholder="ya29...."),
        AuthFieldSpec("account_label", "Contacts Account", required=False, default="Google Contacts"),
    )

    def _token(self, credentials: dict[str, Any]) -> str:
        tok = str(credentials.get("oauth_token") or credentials.get("access_token") or "").strip()
        if not tok:
            raise ValueError("Google Contacts OAuth2 access token is required.")
        return tok

    def _get_json(self, token: str, url: str) -> dict[str, Any]:
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}", "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=12) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise GmailReauthorizationRequired(f"Google Contacts authorization rejected (HTTP {exc.code}).") from exc
            raise

    def validate_credentials(self, credentials: dict[str, Any]) -> str:
        token = self._token(credentials)
        self._get_json(token, "https://people.googleapis.com/v1/people/me/connections?personFields=names&pageSize=1")
        return str(credentials.get("account_label") or "Google Contacts")

    @staticmethod
    def _parse_person(person: dict[str, Any]) -> dict[str, Any]:
        names = person.get("names") or []
        emails = person.get("emailAddresses") or []
        phones = person.get("phoneNumbers") or []
        return {
            "resource_name": str(person.get("resourceName") or ""),
            "name": str((names[0] or {}).get("displayName") or "") if names else "",
            "emails": [str(e.get("value") or "") for e in emails if e.get("value")],
            "phones": [str(p.get("value") or "") for p in phones if p.get("value")],
        }

    def sync(self, credentials: dict[str, Any], granted_scopes: list[str]) -> list[IntegrationItem]:
        if "contacts.read" not in granted_scopes:
            return []
        token = self._token(credentials)
        data = self._get_json(
            token,
            "https://people.googleapis.com/v1/people/me/connections?personFields=names,emailAddresses,phoneNumbers&pageSize=15",
        )
        items: list[IntegrationItem] = []
        for person in data.get("connections", []):
            parsed = self._parse_person(person)
            if not parsed["name"] and not parsed["emails"]:
                continue
            items.append(IntegrationItem(
                id=f"contact-{hashlib.sha1(parsed['resource_name'].encode()).hexdigest()[:10]}",
                provider_id=self.id,
                category=self.category,
                title=parsed["name"] or parsed["emails"][0],
                summary=", ".join(parsed["emails"] + parsed["phones"]) or "Google Contact",
                priority="low",
                actionable=False,
            ))
        return items

    def search_contacts(
        self,
        credentials: dict[str, Any],
        query: str,
        *,
        max_results: int = 15,
        granted_scopes: list[str],
    ) -> list[dict[str, Any]]:
        if "contacts.read" not in granted_scopes:
            raise PermissionError("Google Contacts read scope is not granted.")
        token = self._token(credentials)
        qs = urllib.parse.urlencode({
            "query": (query or "").strip(),
            "readMask": "names,emailAddresses,phoneNumbers",
            "pageSize": max(1, min(int(max_results), 30)),
        })
        data = self._get_json(token, f"https://people.googleapis.com/v1/people:searchContacts?{qs}")
        return [
            self._parse_person(r.get("person") or {})
            for r in data.get("results", [])
            if isinstance(r, dict)
        ]


class SamMailboxProvider(IntegrationProvider):
    """SAM's own dedicated email identity (via Google OAuth or SMTP/IMAP app password)."""

    id = "sam_mailbox"
    name = "SAM's Own Email Identity"
    category = "email"
    description = "Give SAM its own dedicated email address to send, receive, and manage emails autonomously."
    auth_type = "oauth2_or_smtp"
    auth_instructions = "Sign in with SAM's own Google account OR enter SAM's email address and app password (SMTP/IMAP)."
    rate_limit_seconds = 30.0
    requested_scopes = (
        ScopeSpec("sam_mail.read", "Read SAM's Inbox", "Read messages sent to SAM's own email address.", required=True),
        ScopeSpec("sam_mail.send", "Send as SAM", "Send emails from SAM's own email address.", required=True),
        ScopeSpec("sam_mail.draft", "Draft as SAM", "Create verified drafts in SAM's own mailbox (needs Google OAuth).", required=True),
    )
    auth_fields = (
        AuthFieldSpec("email_address", "SAM Email Address", required=False, placeholder="sam-assistant@gmail.com"),
        AuthFieldSpec("app_password", "App Password (for SMTP/IMAP)", secret=True, required=False, placeholder="16-char app password"),
        AuthFieldSpec("smtp_host", "SMTP Host", required=False, default="smtp.gmail.com"),
        AuthFieldSpec("smtp_port", "SMTP Port", required=False, default="465"),
        AuthFieldSpec("imap_host", "IMAP Host", required=False, default="imap.gmail.com"),
    )

    def _is_oauth(self, credentials: dict[str, Any]) -> bool:
        return bool(str(credentials.get("oauth_token") or credentials.get("access_token") or "").strip())

    def validate_credentials(self, credentials: dict[str, Any]) -> str:
        if self._is_oauth(credentials):
            return GmailApiProvider().validate_credentials(credentials)
        addr = str(credentials.get("email_address") or "").strip()
        pwd = str(credentials.get("app_password") or "").strip()
        if not addr or not pwd:
            raise ValueError("Provide either Google OAuth or both Email Address and App Password for SAM's mailbox.")
        imap_host = str(credentials.get("imap_host") or "imap.gmail.com").strip()
        with imaplib.IMAP4_SSL(imap_host, 993, timeout=12) as imap:
            imap.login(addr, pwd)
        return addr

    def sync(self, credentials: dict[str, Any], granted_scopes: list[str]) -> list[IntegrationItem]:
        if "sam_mail.read" not in granted_scopes:
            return []
        if self._is_oauth(credentials):
            raw_items = GmailApiProvider().sync(credentials, ["gmail.readonly"])
            for it in raw_items:
                it.provider_id = self.id
                it.id = f"sammail-{it.id}"
            return raw_items
        addr = str(credentials.get("email_address") or "").strip()
        pwd = str(credentials.get("app_password") or "").strip()
        imap_host = str(credentials.get("imap_host") or "imap.gmail.com").strip()
        items: list[IntegrationItem] = []
        with imaplib.IMAP4_SSL(imap_host, 993, timeout=12) as imap:
            imap.login(addr, pwd)
            imap.select("INBOX")
            _typ, data = imap.search(None, "ALL")
            ids = (data[0] or b"").split()[-8:]
            for num in reversed(ids):
                _ftyp, msg_data = imap.fetch(num, "(RFC822.HEADER)")
                raw_hdr = msg_data[0][1] if msg_data and isinstance(msg_data[0], tuple) else b""
                msg = email.message_from_bytes(raw_hdr)
                subj = str(msg.get("Subject") or "(No Subject)")
                sender = str(msg.get("From") or "")
                items.append(IntegrationItem(
                    id=f"sammail-{num.decode('ascii', errors='ignore')}",
                    provider_id=self.id,
                    category=self.category,
                    title=subj,
                    summary=f"From {sender}",
                    sender=sender,
                    priority="normal",
                    actionable=True,
                ))
        return items

    def search_messages(
        self, credentials: dict[str, Any], query: str, *, max_results: int = 15, granted_scopes: list[str]
    ) -> list[dict[str, Any]]:
        if "sam_mail.read" not in granted_scopes:
            raise PermissionError("sam_mail.read scope is not granted.")
        if self._is_oauth(credentials):
            return GmailApiProvider().search_messages(credentials, query, max_results=max_results, granted_scopes=["gmail.readonly"])
        items = self.sync(credentials, granted_scopes)
        q = (query or "").strip().lower()
        return [
            {"id": it.id, "subject": it.title, "from": it.sender, "snippet": it.summary}
            for it in items
            if not q or q in it.title.lower() or q in it.sender.lower()
        ][:max_results]

    def send_message(
        self, credentials: dict[str, Any], *, to: str, subject: str, body: str, granted_scopes: list[str]
    ) -> dict[str, Any]:
        if "sam_mail.send" not in granted_scopes:
            raise PermissionError("sam_mail.send scope is not granted.")
        if self._is_oauth(credentials):
            msg_id = f"<sam-{int(time.time() * 1000)}@sam.local>"
            return GmailApiProvider().send_message(
                credentials, to=to, subject=subject, body=body, message_id=msg_id, granted_scopes=["gmail.send"]
            )
        import smtplib
        from email.message import EmailMessage

        addr = str(credentials.get("email_address") or "").strip()
        pwd = str(credentials.get("app_password") or "").strip()
        smtp_host = str(credentials.get("smtp_host") or "smtp.gmail.com").strip()
        smtp_port = int(credentials.get("smtp_port") or 465)
        msg = EmailMessage()
        msg["From"] = addr
        msg["To"] = to
        msg["Subject"] = subject
        msg_id = email.utils.make_msgid(domain=(addr.split("@")[-1] or "sam.local"))
        msg["Message-ID"] = msg_id
        msg["Date"] = email.utils.formatdate(localtime=False, usegmt=True)
        msg.set_content(body)
        with smtplib.SMTP_SSL(smtp_host, smtp_port, timeout=15) as smtp:
            smtp.login(addr, pwd)
            smtp.send_message(msg)
        # SMTP acceptance is not delivery proof. Only claim verification after the
        # message is actually found in the account's Sent folder.
        imap_host = str(credentials.get("imap_host") or "imap.gmail.com").strip()
        verified = self._verify_sent_via_imap(imap_host, addr, pwd, msg_id)
        return {
            "from": addr, "to": to, "subject": subject, "message_id": msg_id,
            "verified": verified,
            "state": "READBACK_VERIFIED" if verified else "PROVIDER_ACCEPTED",
            "verification": "imap_sent_folder" if verified else "smtp_accepted_not_verified",
        }

    @staticmethod
    def _verify_sent_via_imap(host: str, addr: str, pwd: str, msg_id: str, *, attempts: int = 3) -> bool:
        """Look for ``msg_id`` in the Sent folder over IMAP. Returns False when it cannot be confirmed."""
        for attempt in range(attempts):
            try:
                with imaplib.IMAP4_SSL(host, 993, timeout=12) as imap:
                    imap.login(addr, pwd)
                    folders = ["[Gmail]/Sent Mail"]
                    try:
                        status, listing = imap.list()
                        if status == "OK":
                            for raw in listing or []:
                                line = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
                                if "\\Sent" in line:
                                    name = line.rsplit(' "/" ', 1)[-1].strip().strip('"')
                                    if name:
                                        folders.insert(0, name)
                    except Exception:
                        pass
                    for folder in folders:
                        status, _ = imap.select(f'"{folder}"', readonly=True)
                        if status != "OK":
                            continue
                        status, data = imap.search(None, "HEADER", "Message-ID", f'"{msg_id}"')
                        if status == "OK" and data and data[0].split():
                            return True
            except Exception:
                pass
            if attempt < attempts - 1:
                time.sleep(1.5)
        return False
