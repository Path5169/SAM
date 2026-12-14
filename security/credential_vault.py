"""security/credential_vault.py

Encrypted credential storage for SAM external integrations using Windows DPAPI
(CryptProtectData / CryptUnprotectData via crypt32.dll).

Credentials are encrypted per-Windows-user at rest and never stored in
plaintext on disk. Every store, read, and revoke operation is recorded in
SAM's audit log without ever logging secret values.
"""
from __future__ import annotations

import base64
import ctypes
import ctypes.wintypes
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

from config.app_paths import data_root

logger = logging.getLogger("sam.security.credential_vault")


class _DATA_BLOB(ctypes.Structure):
    _fields_ = [
        ("cbData", ctypes.wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_char)),
    ]


def _dpapi_available() -> bool:
    return os.name == "nt" and hasattr(ctypes, "windll") and hasattr(ctypes.windll, "crypt32")


def _dpapi_protect(raw_bytes: bytes) -> bytes:
    if not _dpapi_available():
        raise RuntimeError("Windows DPAPI (crypt32.dll) is unavailable on this platform.")
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    blob_in = _DATA_BLOB(len(raw_bytes), ctypes.create_string_buffer(raw_bytes, len(raw_bytes)))
    blob_out = _DATA_BLOB()
    # CRYPTPROTECT_UI_FORBIDDEN = 0x1
    ok = crypt32.CryptProtectData(
        ctypes.byref(blob_in),
        "SAM Integration Vault",
        None,
        None,
        None,
        0x1,
        ctypes.byref(blob_out),
    )
    if not ok:
        raise OSError(f"CryptProtectData failed with error {ctypes.GetLastError()}")
    try:
        return ctypes.string_at(blob_out.pbData, blob_out.cbData)
    finally:
        kernel32.LocalFree(blob_out.pbData)


def _dpapi_unprotect(enc_bytes: bytes) -> bytes:
    if not _dpapi_available():
        raise RuntimeError("Windows DPAPI (crypt32.dll) is unavailable on this platform.")
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    blob_in = _DATA_BLOB(len(enc_bytes), ctypes.create_string_buffer(enc_bytes, len(enc_bytes)))
    blob_out = _DATA_BLOB()
    ok = crypt32.CryptUnprotectData(
        ctypes.byref(blob_in),
        None,
        None,
        None,
        None,
        0x1,
        ctypes.byref(blob_out),
    )
    if not ok:
        raise OSError(f"CryptUnprotectData failed with error {ctypes.GetLastError()}")
    try:
        return ctypes.string_at(blob_out.pbData, blob_out.cbData)
    finally:
        kernel32.LocalFree(blob_out.pbData)


class CredentialVault:
    """User-scoped encrypted credential store backed by Windows DPAPI."""

    def __init__(self, vault_path: Path | None = None, audit_path: Path | None = None) -> None:
        base = data_root() / "data"
        self._vault_path = vault_path or (base / "vault.dpapi.json")
        self._audit_path = audit_path or (base / "audit.log")
        self._vault_path.parent.mkdir(parents=True, exist_ok=True)
        self._audit_path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def backend_name(self) -> str:
        return "windows_dpapi" if _dpapi_available() else "unavailable"

    def _audit(self, action: str, integration_id: str, detail: str = "") -> None:
        entry = {
            "timestamp": time.time(),
            "category": "credential_vault",
            "action": action,
            "target": integration_id,
            "detail": detail,
        }
        try:
            with self._audit_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")
        except Exception as exc:
            logger.warning("Failed to write vault audit log: %r", exc)

    def _read_store(self) -> dict[str, str]:
        if not self._vault_path.exists():
            return {}
        try:
            data = json.loads(self._vault_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception as exc:
            logger.error("Corrupted vault file %s: %r", self._vault_path, exc)
            return {}

    def _write_store(self, data: dict[str, str]) -> None:
        tmp = self._vault_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(self._vault_path)

    def store(self, integration_id: str, credentials: dict[str, Any]) -> None:
        """Encrypt and persist credentials for `integration_id`."""
        if not credentials:
            raise ValueError("credentials cannot be empty")
        raw = json.dumps(credentials).encode("utf-8")
        encrypted = _dpapi_protect(raw)
        store = self._read_store()
        store[integration_id] = base64.b64encode(encrypted).decode("ascii")
        self._write_store(store)
        self._audit("store", integration_id, f"stored encrypted keys={sorted(credentials.keys())}")

    def load(self, integration_id: str) -> dict[str, Any] | None:
        """Decrypt and return credentials for `integration_id`, or None if absent."""
        store = self._read_store()
        b64 = store.get(integration_id)
        if not b64:
            return None
        try:
            enc = base64.b64decode(b64.encode("ascii"))
            raw = _dpapi_unprotect(enc)
            data = json.loads(raw.decode("utf-8"))
            self._audit("load", integration_id, "decrypted credentials for authorized sync")
            return data if isinstance(data, dict) else None
        except Exception as exc:
            self._audit("load_error", integration_id, f"decryption failed: {type(exc).__name__}")
            raise RuntimeError(f"Failed to decrypt credentials for {integration_id}: {exc}") from exc

    def delete(self, integration_id: str) -> bool:
        """Revoke and remove stored credentials for `integration_id`."""
        store = self._read_store()
        if integration_id not in store:
            return False
        del store[integration_id]
        self._write_store(store)
        self._audit("revoke", integration_id, "credentials deleted from DPAPI vault")
        return True

    def has_credentials(self, integration_id: str) -> bool:
        return integration_id in self._read_store()
