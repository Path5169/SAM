"""security/google_auth.py

Google Sign-In (OpenID Connect) session manager for SAM.

Deliberately separate from Gmail/Calendar integration scopes:
- Scopes: `openid email profile`
- Uses OAuth2 Authorization Code + PKCE (S256) on a 127.0.0.1 loopback callback.
- Stores tokens encrypted in Windows DPAPI `CredentialVault` under `google_oidc_signin`.
- Persists non-secret profile metadata (`email`, `name`, `picture`, `sub`) in `data/google_session.json`.
"""
from __future__ import annotations

import asyncio
import json
import secrets
import time
import urllib.parse
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any

from config.app_paths import data_root
from integrations.oauth2 import (
    OAuthSession,
    exchange_code_for_tokens,
    extract_google_oauth_config,
    generate_pkce_pair,
    start_loopback_callback_server,
    wait_for_oauth_callback,
)
from security.credential_vault import CredentialVault

VAULT_KEY = "google_oidc_signin"


def _fetch_google_userinfo(access_token: str) -> dict[str, Any]:
    req = urllib.request.Request(
        "https://openidconnect.googleapis.com/v1/userinfo",
        headers={"Authorization": f"Bearer {access_token}", "User-Agent": "SAM-OS/1.0"},
    )
    with urllib.request.urlopen(req, timeout=12) as resp:
        return json.loads(resp.read().decode("utf-8"))


class GoogleAuthManager:
    """Manages 'Continue with Google' OIDC authentication and session persistence."""

    def __init__(self, vault: CredentialVault | None = None, session_path: Path | None = None) -> None:
        base = data_root() / "data"
        base.mkdir(parents=True, exist_ok=True)
        self._vault = vault or CredentialVault()
        self._session_path = session_path or (base / "google_session.json")
        self._session: dict[str, Any] | None = None
        self._load_session()

    def _load_session(self) -> None:
        if not self._session_path.exists():
            self._session = None
            return
        try:
            data = json.loads(self._session_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("email") and self._vault.has_credentials(VAULT_KEY):
                self._session = data
            else:
                self._session = None
        except Exception:
            self._session = None

    def _save_session(self, profile: dict[str, Any] | None) -> None:
        self._session = profile
        if profile is None:
            self._session_path.unlink(missing_ok=True)
            return
        tmp = self._session_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(profile, indent=2), encoding="utf-8")
        tmp.replace(self._session_path)

    def get_session(self) -> dict[str, Any]:
        if self._session is None:
            return {"signed_in": False, "user": None}
        return {"signed_in": True, "user": dict(self._session)}

    async def start_signin(
        self,
        client_id: str = "",
        client_secret: str = "",
        *,
        include_workspace_scopes: bool = True,
        open_browser: bool = True,
        timeout_seconds: float = 180.0,
    ) -> tuple[dict[str, Any], asyncio.Task[dict[str, Any]]]:
        cid, csecret = extract_google_oauth_config({
            "client_id": client_id,
            "client_secret": client_secret,
        })
        if not cid:
            raise ValueError("Google OAuth2 Client ID is required for Sign-In.")

        scopes = ["openid", "email", "profile"]
        if include_workspace_scopes:
            scopes.extend([
                "https://www.googleapis.com/auth/gmail.readonly",
                "https://www.googleapis.com/auth/calendar.readonly",
            ])

        state = secrets.token_urlsafe(24)
        verifier, challenge = generate_pkce_pair()
        server, redirect_uri, cb_result = start_loopback_callback_server(state)

        params = {
            "client_id": cid,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": " ".join(scopes),
            "access_type": "offline",
            "prompt": "consent select_account" if include_workspace_scopes else "select_account",
            "state": state,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        }
        auth_url = "https://accounts.google.com/o/oauth2/v2/auth?" + urllib.parse.urlencode(params)
        oauth_session = OAuthSession(
            provider_id=VAULT_KEY,
            state=state,
            code_verifier=verifier,
            redirect_uri=redirect_uri,
            auth_url=auth_url,
            token_url="https://oauth2.googleapis.com/token",
            client_id=cid,
            client_secret=csecret,
            extra={"granted_oauth_scopes": scopes},
        )

        if open_browser:
            try:
                webbrowser.open(auth_url)
            except Exception:
                pass

        async def _complete() -> dict[str, Any]:
            code = await wait_for_oauth_callback(server, cb_result, timeout_seconds=timeout_seconds)
            creds = await asyncio.to_thread(exchange_code_for_tokens, oauth_session, code)
            userinfo = await asyncio.to_thread(_fetch_google_userinfo, creds["access_token"])
            self._vault.store(VAULT_KEY, creds)
            profile = {
                "sub": userinfo.get("sub", ""),
                "email": userinfo.get("email", ""),
                "name": userinfo.get("name", ""),
                "picture": userinfo.get("picture", ""),
                "signed_in_at": time.time(),
            }
            self._save_session(profile)
            return self.get_session()

        task = asyncio.create_task(_complete(), name="google-oidc-signin")
        return {"auth_url": auth_url, "redirect_uri": redirect_uri}, task

    def logout(self) -> dict[str, Any]:
        self._vault.delete(VAULT_KEY)
        self._save_session(None)
        return self.get_session()
