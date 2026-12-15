"""integrations/oauth2.py

Local-first OAuth2 Authorization Code + PKCE (S256) flow for SAM integrations.

Supports:
- Google Calendar OAuth2 (user-supplied Desktop OAuth client_id + optional client_secret)
- Mastodon dynamic OAuth2 app registration (/api/v1/apps) + authorize + token exchange
- Loopback HTTP callback server on 127.0.0.1 with CSRF `state` verification
- Refresh token exchange for long-lived authorized sessions
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import html
import json
import logging
import os
import secrets
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

logger = logging.getLogger("sam.integrations.oauth2")


def generate_pkce_pair() -> tuple[str, str]:
    """Return (code_verifier, code_challenge_s256)."""
    verifier = base64.urlsafe_b64encode(secrets.token_bytes(32)).rstrip(b"=").decode("ascii")
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


@dataclass
class OAuthSession:
    provider_id: str
    state: str
    code_verifier: str
    redirect_uri: str
    auth_url: str
    token_url: str
    client_id: str
    client_secret: str = ""
    extra: dict[str, Any] | None = None


class _CallbackResult:
    def __init__(self) -> None:
        self.event = threading.Event()
        self.code: str | None = None
        self.state: str | None = None
        self.error: str | None = None


def start_loopback_callback_server(
    expected_state: str,
    *,
    preferred_port: int = 8765,
) -> tuple[HTTPServer, str, _CallbackResult]:
    """Start a single-use loopback HTTP server on 127.0.0.1 (default port 8765, falling back to ephemeral) and return (server, redirect_uri, result)."""
    result = _CallbackResult()

    class CallbackHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path != "/oauth/callback":
                self.send_error(404)
                return
            qs = urllib.parse.parse_qs(parsed.query)
            state = (qs.get("state") or [""])[0]
            err = (qs.get("error") or [""])[0]
            code = (qs.get("code") or [""])[0]

            if state != expected_state:
                result.error = "OAuth state mismatch (possible CSRF)."
                body = "<h2>SAM Authorization Failed</h2><p>State mismatch.</p>"
                status = 400
            elif err:
                result.error = f"Provider denied authorization: {err}"
                body = f"<h2>SAM Authorization Denied</h2><p>{html.escape(err)}</p>"
                status = 400
            elif not code:
                result.error = "Missing authorization code in callback."
                body = "<h2>SAM Authorization Failed</h2><p>No authorization code received.</p>"
                status = 400
            else:
                result.code = code
                result.state = state
                body = (
                    "<html><body style='background:#05080d;color:#e2e8f0;font-family:system-ui;padding:40px;text-align:center'>"
                    "<h2 style='color:#22d3ee'>SAM Authorization Complete</h2>"
                    "<p>Credentials encrypted via Windows DPAPI. You may close this tab and return to SAM Command Center.</p>"
                    "</body></html>"
                )
                status = 200

            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body.encode("utf-8"))
            result.event.set()

    try:
        server = HTTPServer(("127.0.0.1", preferred_port), CallbackHandler)
    except OSError:
        server = HTTPServer(("127.0.0.1", 0), CallbackHandler)
    port = server.server_address[1]
    redirect_uri = f"http://127.0.0.1:{port}/oauth/callback"

    def _serve():
        try:
            while not result.event.is_set():
                server.handle_request()
        except Exception:
            pass

    t = threading.Thread(target=_serve, daemon=True, name="sam-oauth-callback")
    t.start()
    return server, redirect_uri, result


def _post_form(url: str, data: dict[str, str]) -> dict[str, Any]:
    encoded = urllib.parse.urlencode(data).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=encoded,
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "User-Agent": "SAM-CommandCenter/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")
            parsed = json.loads(body)
            detail = parsed.get("error_description") or parsed.get("error") or body
        except Exception:
            detail = body or str(exc)
        raise RuntimeError(f"OAuth2 token exchange failed ({exc.code}): {detail}") from exc


def register_mastodon_app(instance_url: str, redirect_uri: str) -> tuple[str, str]:
    """Dynamically register an OAuth2 app on a Mastodon instance."""
    base = instance_url.strip().rstrip("/")
    if not base.startswith("http"):
        base = f"https://{base}"
    res = _post_form(
        f"{base}/api/v1/apps",
        {
            "client_name": "SAM Local AI Command Center",
            "redirect_uris": redirect_uri,
            "scopes": "read:notifications read:accounts",
            "website": "http://127.0.0.1:5173",
        },
    )
    client_id = str(res.get("client_id") or "")
    client_secret = str(res.get("client_secret") or "")
    if not client_id:
        raise RuntimeError(f"Mastodon app registration failed: {res}")
    return client_id, client_secret


def _google_client_cache_path():
    from config.app_paths import data_root
    p = data_root() / "data" / "google_oauth_client.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def load_saved_google_oauth_client() -> dict[str, str]:
    """Return the cached Google OAuth client ID.

    Client secrets are intentionally not loaded from or written to this cache.
    When a provider needs one, it is supplied by the current authorization flow
    and is stored only with the encrypted integration credentials after OAuth
    completes.
    """
    try:
        p = _google_client_cache_path()
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("client_id"):
                return {
                    "client_id": str(data.get("client_id") or "").strip(),
                    "client_secret": "",
                }
    except Exception:
        pass
    return {"client_id": "", "client_secret": ""}


def extract_google_oauth_config(config: dict[str, Any]) -> tuple[str, str]:
    """Extract (client_id, client_secret) from config, Google credentials.json, or saved cache."""
    raw_json = config.get("credentials_json")
    client_id = str(config.get("client_id") or "").strip()
    client_secret = str(config.get("client_secret") or "").strip()

    if raw_json:
        parsed = raw_json if isinstance(raw_json, dict) else json.loads(str(raw_json))
        if isinstance(parsed, dict):
            block = parsed.get("installed") or parsed.get("web") or parsed
            if isinstance(block, dict):
                client_id = str(block.get("client_id") or client_id).strip()
                client_secret = str(block.get("client_secret") or client_secret).strip()

    if not client_id:
        saved = load_saved_google_oauth_client()
        client_id = saved.get("client_id", "")
    if not client_id:
        client_id = str(os.environ.get("SAM_GOOGLE_CLIENT_ID") or "").strip()
    if not client_secret:
        client_secret = str(os.environ.get("SAM_GOOGLE_CLIENT_SECRET") or "").strip()

    if client_id:
        try:
            _google_client_cache_path().write_text(
                json.dumps({"client_id": client_id}, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    return client_id, client_secret


def prepare_oauth_session(provider_id: str, config: dict[str, Any], redirect_uri: str, state: str) -> OAuthSession:
    """Build authorization URL and PKCE parameters for a supported OAuth2 provider."""
    verifier, challenge = generate_pkce_pair()

    if provider_id in ("google_workspace", "sam_mailbox", "google_calendar", "gmail", "google_drive", "google_contacts"):
        client_id, client_secret = extract_google_oauth_config(config)
        if not client_id:
            raise ValueError("Google OAuth2 Client ID (or credentials.json) is required.")
        workspace_scope = (
            "openid email profile "
            "https://www.googleapis.com/auth/gmail.readonly "
            "https://www.googleapis.com/auth/gmail.compose "
            "https://www.googleapis.com/auth/gmail.send "
            "https://www.googleapis.com/auth/calendar.events "
            "https://www.googleapis.com/auth/drive.readonly "
            "https://www.googleapis.com/auth/drive.file "
            "https://www.googleapis.com/auth/contacts.readonly"
        )
        scope_map = {
            "google_workspace": workspace_scope,
            "sam_mailbox": (
                "openid email profile "
                "https://www.googleapis.com/auth/gmail.readonly "
                "https://www.googleapis.com/auth/gmail.compose "
                "https://www.googleapis.com/auth/gmail.send"
            ),
            "gmail": (
                "https://www.googleapis.com/auth/gmail.readonly "
                "https://www.googleapis.com/auth/gmail.compose "
                "https://www.googleapis.com/auth/gmail.send"
            ),
            "google_calendar": "https://www.googleapis.com/auth/calendar.events",
            "google_drive": (
                "https://www.googleapis.com/auth/drive.readonly "
                "https://www.googleapis.com/auth/drive.file"
            ),
            "google_contacts": "https://www.googleapis.com/auth/contacts.readonly",
        }
        label_map = {
            "google_workspace": "Google Workspace",
            "sam_mailbox": "SAM Dedicated Mailbox",
            "gmail": "Gmail",
            "google_calendar": "Google Calendar",
            "google_drive": "Google Drive",
            "google_contacts": "Google Contacts",
        }
        scope = scope_map[provider_id]
        params = {
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": scope,
            "access_type": "offline",
            "prompt": "consent",
            "state": state,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        }
        auth_url = "https://accounts.google.com/o/oauth2/v2/auth?" + urllib.parse.urlencode(params)
        return OAuthSession(
            provider_id=provider_id,
            state=state,
            code_verifier=verifier,
            redirect_uri=redirect_uri,
            auth_url=auth_url,
            token_url="https://oauth2.googleapis.com/token",
            client_id=client_id,
            client_secret=client_secret,
            extra={"account_label": str(config.get("account_label") or label_map[provider_id])},
        )

    if provider_id == "social_mastodon_rss":
        instance_url = str(config.get("instance_url") or "https://mastodon.social").strip().rstrip("/")
        if not instance_url.startswith("http"):
            instance_url = f"https://{instance_url}"
        client_id, client_secret = register_mastodon_app(instance_url, redirect_uri)
        params = {
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": "read:notifications read:accounts",
            "state": state,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        }
        auth_url = f"{instance_url}/oauth/authorize?" + urllib.parse.urlencode(params)
        return OAuthSession(
            provider_id=provider_id,
            state=state,
            code_verifier=verifier,
            redirect_uri=redirect_uri,
            auth_url=auth_url,
            token_url=f"{instance_url}/oauth/token",
            client_id=client_id,
            client_secret=client_secret,
            extra={"instance_url": instance_url},
        )

    raise ValueError(f"OAuth2 browser flow is not supported for provider '{provider_id}'.")


def exchange_code_for_tokens(session: OAuthSession, code: str) -> dict[str, Any]:
    """Exchange authorization code + PKCE verifier for access/refresh tokens."""
    payload: dict[str, str] = {
        "grant_type": "authorization_code",
        "code": code,
        "redirect_uri": session.redirect_uri,
        "client_id": session.client_id,
        "code_verifier": session.code_verifier,
    }
    if session.client_secret:
        payload["client_secret"] = session.client_secret

    tokens = _post_form(session.token_url, payload)
    access_token = str(tokens.get("access_token") or "")
    if not access_token:
        raise RuntimeError(f"OAuth2 token exchange did not return access_token: {tokens}")

    expires_in = int(tokens.get("expires_in") or 3600)
    creds: dict[str, Any] = {
        **(session.extra or {}),
        "oauth_token": access_token,
        "access_token": access_token,
        "refresh_token": tokens.get("refresh_token", ""),
        "token_url": session.token_url,
        "client_id": session.client_id,
        "client_secret": session.client_secret,
        "expires_at": time.time() + expires_in,
    }
    return creds


def refresh_oauth_credentials(credentials: dict[str, Any]) -> dict[str, Any] | None:
    """Refresh expired OAuth2 credentials if a refresh_token is available."""
    refresh_token = str(credentials.get("refresh_token") or "").strip()
    token_url = str(credentials.get("token_url") or "").strip()
    client_id = str(credentials.get("client_id") or "").strip()
    if not refresh_token or not token_url or not client_id:
        return None
    payload: dict[str, str] = {
        "grant_type": "refresh_token",
        "refresh_token": refresh_token,
        "client_id": client_id,
    }
    if credentials.get("client_secret"):
        payload["client_secret"] = str(credentials["client_secret"])
    tokens = _post_form(token_url, payload)
    new_access = str(tokens.get("access_token") or "")
    if not new_access:
        return None
    expires_in = int(tokens.get("expires_in") or 3600)
    updated = dict(credentials)
    updated["oauth_token"] = new_access
    updated["access_token"] = new_access
    updated["expires_at"] = time.time() + expires_in
    if tokens.get("refresh_token"):
        updated["refresh_token"] = tokens["refresh_token"]
    return updated


async def wait_for_oauth_callback(
    server: HTTPServer,
    result: _CallbackResult,
    timeout_seconds: float = 180.0,
) -> str:
    """Await the loopback callback without blocking the asyncio event loop."""
    try:
        ok = await asyncio.to_thread(result.event.wait, timeout_seconds)
        if not ok:
            raise TimeoutError("Timed out waiting for OAuth2 browser authorization.")
        if result.error:
            raise RuntimeError(result.error)
        if not result.code:
            raise RuntimeError("No authorization code received.")
        return result.code
    finally:
        try:
            server.server_close()
        except Exception:
            pass
