"""Short-lived, challenge-verified QR pairing sessions with explicit desktop approval.

Security properties:
- QR codes contain ONLY a short-lived pairing_id + cryptographic challenge +
  reachable endpoints, NEVER permanent authentication keys.
- Single-use challenge: claiming a pairing session marks it consumed so it
  cannot be replayed.
- Explicit desktop approval required before issuing a per-device key.
"""
from __future__ import annotations

import hmac
import secrets
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any

from .authority import get_or_create_hub_id, issue_device_key


class PairingState(StrEnum):
    WAITING_FOR_SCAN = "waiting_for_scan"
    DEVICE_DETECTED = "device_detected"
    AWAITING_APPROVAL = "awaiting_approval"
    AUTHENTICATING = "authenticating"
    CONNECTED = "connected"
    DISCONNECTED = "disconnected"
    REVOKED = "revoked"
    REJECTED = "rejected"
    EXPIRED = "expired"


@dataclass
class PairingSession:
    pairing_id: str
    challenge: str
    created_at: float
    expires_at: float
    endpoints: dict[str, Any] = field(default_factory=dict)
    hub_name: str = "SAM Desktop"
    hub_id: str = ""
    state: PairingState = PairingState.WAITING_FOR_SCAN
    consumed: bool = False
    device_name: str | None = None
    device_model: str | None = None
    remote_addr: str | None = None
    issued_device_id: str | None = None
    issued_device_key: str | None = None

    def is_expired(self, now: float | None = None) -> bool:
        ts = time.time() if now is None else now
        return ts > self.expires_at

    def to_public_dict(self) -> dict[str, Any]:
        """Safe status snapshot (never includes issued_device_key)."""
        return {
            "pairing_id": self.pairing_id,
            "state": self.state.value,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "expired": self.is_expired(),
            "device_name": self.device_name,
            "device_model": self.device_model,
            "remote_addr": self.remote_addr,
            "issued_device_id": self.issued_device_id,
            "hub_name": self.hub_name,
            "hub_id": self.hub_id,
        }

    def to_qr_payload(self) -> dict[str, Any]:
        """Short-lived QR payload containing NO permanent secrets."""
        return {
            "v": 2,
            "pairing_id": self.pairing_id,
            "challenge": self.challenge,
            "expires_at": self.expires_at,
            "hub_name": self.hub_name,
            "hub_id": self.hub_id,
            "endpoints": self.endpoints,
        }


class PairingManager:
    """Thread-safe manager for short-lived QR pairing sessions."""

    def __init__(self, default_ttl_s: float = 120.0) -> None:
        self._default_ttl_s = default_ttl_s
        self._sessions: dict[str, PairingSession] = {}
        self._lock = threading.Lock()

    def create_session(
        self,
        *,
        endpoints: dict[str, Any] | None = None,
        hub_name: str = "SAM Desktop",
        ttl_s: float | None = None,
    ) -> PairingSession:
        now = time.time()
        ttl = self._default_ttl_s if ttl_s is None else max(15.0, ttl_s)
        session = PairingSession(
            pairing_id=f"pair_{uuid.uuid4().hex[:16]}",
            challenge=secrets.token_hex(32),
            created_at=now,
            expires_at=now + ttl,
            endpoints=endpoints or {},
            hub_name=hub_name,
            hub_id=get_or_create_hub_id(),
        )
        with self._lock:
            self._prune_expired_locked(now)
            self._sessions[session.pairing_id] = session
        return session

    def _prune_expired_locked(self, now: float) -> None:
        stale = [pid for pid, s in self._sessions.items() if now - s.expires_at > 600.0]
        for pid in stale:
            self._sessions.pop(pid, None)

    def get_session(self, pairing_id: str) -> PairingSession | None:
        with self._lock:
            s = self._sessions.get(pairing_id)
            if s is not None and s.is_expired() and s.state in (
                PairingState.WAITING_FOR_SCAN,
                PairingState.DEVICE_DETECTED,
                PairingState.AWAITING_APPROVAL,
            ):
                s.state = PairingState.EXPIRED
            return s

    def claim_session(
        self,
        *,
        pairing_id: str,
        challenge: str,
        device_name: str,
        device_model: str | None = None,
        remote_addr: str | None = None,
    ) -> tuple[bool, str, PairingSession | None]:
        """Claim a QR pairing session from SAM Mobile. Prevents replay attacks."""
        with self._lock:
            s = self._sessions.get(pairing_id)
            if s is None:
                return False, "unknown_pairing_id", None
            if s.is_expired():
                s.state = PairingState.EXPIRED
                return False, "pairing_expired", s
            if s.consumed:
                return False, "pairing_already_claimed", s
            if not hmac.compare_digest(s.challenge, challenge):
                return False, "invalid_pairing_challenge", s

            s.consumed = True
            s.device_name = (device_name or "Android Device").strip()[:64]
            s.device_model = (device_model or "").strip()[:64] or None
            s.remote_addr = remote_addr
            s.state = PairingState.AWAITING_APPROVAL
            return True, "awaiting_approval", s

    def approve_session(self, pairing_id: str) -> tuple[bool, str, PairingSession | None]:
        """Explicitly approve a claimed pairing session on Desktop and mint a per-device key."""
        with self._lock:
            s = self._sessions.get(pairing_id)
            if s is None:
                return False, "unknown_pairing_id", None
            if s.is_expired():
                s.state = PairingState.EXPIRED
                return False, "pairing_expired", s
            if s.state != PairingState.AWAITING_APPROVAL:
                return False, f"invalid_state:{s.state.value}", s

            device_id, device_key = issue_device_key(s.device_name or "SAM Mobile")
            s.issued_device_id = device_id
            s.issued_device_key = device_key
            s.state = PairingState.AUTHENTICATING
            return True, "approved", s

    def mark_connected(self, pairing_id: str) -> None:
        with self._lock:
            s = self._sessions.get(pairing_id)
            if s is not None:
                s.state = PairingState.CONNECTED
                # Wipe plaintext key from transient pairing session once delivered
                s.issued_device_key = None

    def reject_session(self, pairing_id: str) -> tuple[bool, str]:
        with self._lock:
            s = self._sessions.get(pairing_id)
            if s is None:
                return False, "unknown_pairing_id"
            s.state = PairingState.REJECTED
            s.issued_device_key = None
            return True, "rejected"


_pairing_manager: PairingManager | None = None


def get_pairing_manager() -> PairingManager:
    global _pairing_manager
    if _pairing_manager is None:
        _pairing_manager = PairingManager()
    return _pairing_manager
