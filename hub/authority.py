"""hub.authority: Master key management for the SAM Hub-and-Spoke network.

Two auth mechanisms coexist here, deliberately:

1. The legacy **shared master key** (`get_or_create_master_key`,
   `verify_auth_token`): one key, every paired device holds an identical
   copy, no way to tell devices apart or revoke just one. Kept only for
   backward compatibility with already-paired clients that don't send a
   `device_id` in their auth_response.
2. The newer **per-device key registry** (`issue_device_key`,
   `verify_device_token`, `revoke_device`): each paired device gets its own
   key and its own row in `data/paired_devices.json`, so a lost/stolen phone
   can be individually revoked without re-pairing every other device or the
   hub itself.

Callers should prefer (2): check for a `device_id` in the incoming
auth_response and call `verify_device_token`; only fall back to (1) when no
`device_id` is present (an old client that pre-dates per-device pairing).
New pairings (`scripts/print_pairing_code.py`) always issue a per-device key.
"""
from __future__ import annotations
import hashlib, hmac, json, logging, os, secrets, time, uuid
from pathlib import Path
from typing import Any

from config.app_paths import data_root

log = logging.getLogger("hub.authority")
_HUB_DATA = data_root() / "data"
_KEY_FILE       = _HUB_DATA / "hub_master.key"
_HUB_ID_FILE    = _HUB_DATA / "hub_id.txt"
_SPOKE_KEY_FILE = _HUB_DATA / "hub_key.txt"
_DEVICES_FILE   = _HUB_DATA / "paired_devices.json"


def get_or_create_hub_id() -> str:
    """Persistent unique identifier for this SAM Desktop hub."""
    _HUB_ID_FILE.parent.mkdir(parents=True, exist_ok=True)
    if _HUB_ID_FILE.exists():
        val = _HUB_ID_FILE.read_text(encoding="utf-8").strip()
        if val:
            return val
    val = f"hub_{uuid.uuid4().hex[:16]}"
    _HUB_ID_FILE.write_text(val, encoding="utf-8")
    return val

def get_or_create_master_key() -> str:
    _KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
    if _KEY_FILE.exists():
        k = _KEY_FILE.read_text().strip()
        if len(k) == 64: return k
    k = secrets.token_hex(32)
    _KEY_FILE.write_text(k); _KEY_FILE.chmod(0o600)
    log.info("Generated new master key → %s", _KEY_FILE)
    return k

def get_spoke_key() -> str | None:
    env = os.environ.get("SAM_HUB_KEY","").strip()
    if env and len(env)==64: return env
    if _SPOKE_KEY_FILE.exists():
        k = _SPOKE_KEY_FILE.read_text().strip()
        if len(k)==64: return k
    return None

def get_hub_url() -> str | None:
    url = os.environ.get("SAM_HUB_URL","").strip()
    if url: return url
    f = _HUB_DATA / "hub_url.txt"
    if f.exists(): return f.read_text().strip()
    return None

def make_auth_token(key: str, challenge: str) -> str:
    return hmac.new(key.encode(), challenge.encode(), hashlib.sha256).hexdigest()

def verify_auth_token(master_key: str, challenge: str, token: str) -> bool:
    return hmac.compare_digest(make_auth_token(master_key, challenge), token)



# Per-device key registry (pairing, revocation)


_devices_lock = None  # created lazily to avoid importing threading at module load for callers that never use this


def _lock():
    global _devices_lock
    if _devices_lock is None:
        import threading
        _devices_lock = threading.Lock()
    return _devices_lock


def _load_devices() -> dict[str, dict[str, Any]]:
    if not _DEVICES_FILE.exists():
        return {}
    try:
        raw = json.loads(_DEVICES_FILE.read_text())
    except (json.JSONDecodeError, OSError):
        log.warning("paired_devices.json unreadable/corrupt; treating as empty")
        return {}
    return raw.get("devices", {}) if isinstance(raw, dict) else {}


def _save_devices(devices: dict[str, dict[str, Any]]) -> None:
    _DEVICES_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = _DEVICES_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"devices": devices}, indent=2))
    tmp.chmod(0o600)
    tmp.replace(_DEVICES_FILE)  # atomic on POSIX; avoids a torn file if the process dies mid-write


def issue_device_key(nickname: str) -> tuple[str, str]:
    """Mint a new per-device identity for pairing. Returns (device_id, key).
    Called once per pairing (e.g. from scripts/print_pairing_code.py); the
    device_id and key both go into the QR/JSON payload the app scans."""
    with _lock():
        devices = _load_devices()
        device_id = uuid.uuid4().hex
        key = secrets.token_hex(32)
        devices[device_id] = {
            "key": key,
            "nickname": nickname,
            "paired_at": time.time(),
            "revoked": False,
            "revoked_at": None,
        }
        _save_devices(devices)
    log.info("Issued device key for %r → device_id=%s", nickname, device_id)
    return device_id, key


def get_device(device_id: str) -> dict[str, Any] | None:
    with _lock():
        return _load_devices().get(device_id)


def list_devices() -> list[dict[str, Any]]:
    with _lock():
        devices = _load_devices()
    return [{"device_id": did, **info} for did, info in devices.items()]


def is_revoked(device_id: str) -> bool:
    info = get_device(device_id)
    return info is None or bool(info.get("revoked"))


def revoke_device(device_id: str) -> bool:
    """Revoke a single paired device without touching any other device's key
    or the hub's own master key. Returns False if device_id is unknown."""
    with _lock():
        devices = _load_devices()
        info = devices.get(device_id)
        if info is None:
            return False
        info["revoked"] = True
        info["revoked_at"] = time.time()
        _save_devices(devices)
    log.info("Revoked device %s (%s)", device_id, info.get("nickname"))
    return True


def unrevoke_device(device_id: str) -> bool:
    with _lock():
        devices = _load_devices()
        info = devices.get(device_id)
        if info is None:
            return False
        info["revoked"] = False
        info["revoked_at"] = None
        _save_devices(devices)
    return True


def verify_device_token(device_id: str, challenge: str, token: str) -> bool:
    """Per-device equivalent of verify_auth_token. Returns False for unknown
    or revoked devices, independent of whether the token itself is well
    formed: a revoked device's key is not even compared."""
    info = get_device(device_id)
    if info is None or info.get("revoked"):
        return False
    return hmac.compare_digest(make_auth_token(info["key"], challenge), token)


def rotate_device_key(device_id: str) -> str | None:
    """Mint a new key for an active paired device. Returns None if unknown or revoked."""
    with _lock():
        devices = _load_devices()
        info = devices.get(device_id)
        if info is None or info.get("revoked"):
            return None
        new_key = secrets.token_hex(32)
        info["key"] = new_key
        info["rotated_at"] = time.time()
        _save_devices(devices)
    log.info("Rotated key for device %s", device_id)
    return new_key


def update_device_last_seen(device_id: str, transport_type: str = "unknown") -> None:
    """Update last-seen timestamp and transport type for an authenticated device."""
    with _lock():
        devices = _load_devices()
        info = devices.get(device_id)
        if info is None:
            return
        info["last_seen_at"] = time.time()
        info["last_transport"] = transport_type
        _save_devices(devices)
