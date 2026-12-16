"""integrations/base.py

Modular, permission-gated integration framework for SAM.

Every external or local data source implements `IntegrationProvider` with
explicitly declared scopes, authentication fields, rate limits, and a
read-only-by-default sync contract. Credentials are never stored in
`IntegrationRecord` — they live exclusively in `security.CredentialVault`.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class ScopeSpec:
    id: str
    label: str
    description: str
    required: bool = True
    sensitive: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class AuthFieldSpec:
    key: str
    label: str
    secret: bool = False
    required: bool = True
    placeholder: str = ""
    default: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class IntegrationItem:
    id: str
    provider_id: str
    category: str
    title: str
    summary: str
    sender: str = ""
    timestamp: float = field(default_factory=time.time)
    priority: str = "normal"  # "low" | "normal" | "high" | "urgent"
    actionable: bool = False
    deadline: str | None = None
    raw_preview: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class IntegrationRecord:
    id: str
    enabled: bool = False
    connected: bool = False
    status: str = "disconnected"  # "disconnected" | "connected" | "syncing" | "error" | "reauth_required"
    granted_scopes: list[str] = field(default_factory=list)
    sync_interval_seconds: int = 300
    last_sync_at: float | None = None
    last_error: str | None = None
    account_label: str = ""
    items_count: int = 0
    accessible_data_summary: str = "Not connected. No data accessible."

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Ledger states in which a mail mutation really happened at the provider.
MUTATION_OK_STATES = frozenset({"COMPLETED", "READBACK_VERIFIED", "PROVIDER_ACCEPTED"})


def mutation_outcome(result: dict[str, Any]) -> dict[str, Any]:
    """Make a mail-mutation result honest for the tool registry.

    ``ToolRegistry.invoke`` treats a returned dict as success unless it carries
    ``success: False``. Ledger results use ``state`` instead, so a FAILED,
    MISSING_INFORMATION or UNKNOWN action used to be recorded as a successful
    tool call. This adds an explicit ``success`` flag (and an ``error`` for the
    registry to raise) without changing any other field.
    """
    out = dict(result)
    state = str(out.get("state") or "").upper()
    if state in MUTATION_OK_STATES:
        out["success"] = True
        return out
    key = str(out.get("action_key") or "")
    if state in {"UNKNOWN", "EXECUTING"}:
        out["error"] = (
            f"Outcome UNKNOWN: the provider did not confirm this action ({out.get('error') or 'no readback'}). "
            f"Do NOT retry or report it as sent. Call gmail.reconcile with action_key={key} to check."
        )
    else:
        out["error"] = str(out.get("error") or f"Mail action ended in state {state or 'UNSPECIFIED'}.")
    out["success"] = False
    return out


class IntegrationProvider(ABC):
    """Abstract base for all SAM external/local service integrations."""

    id: str
    name: str
    category: str  # "email" | "calendar" | "social" | "tasks" | "storage" | "browser"
    description: str
    auth_type: str  # "imap_app_password" | "oauth2_or_ical" | "token_or_rss" | "local_folder" | "local_browser"
    auth_instructions: str = ""
    rate_limit_seconds: float = 30.0
    requested_scopes: tuple[ScopeSpec, ...] = ()
    auth_fields: tuple[AuthFieldSpec, ...] = ()

    @abstractmethod
    def validate_credentials(self, credentials: dict[str, Any]) -> str:
        """Validate/test credentials against the provider. Returns account label on success, raises on failure."""

    @abstractmethod
    def sync(self, credentials: dict[str, Any], granted_scopes: list[str]) -> list[IntegrationItem]:
        """Fetch recent items within granted scopes. Must never mutate external state unless explicitly scoped."""

    def describe_access(self, granted_scopes: list[str], account_label: str) -> str:
        if not granted_scopes:
            return "Connected with zero active scopes (no data readable)."
        return f"Account '{account_label or self.id}' — active scopes: {', '.join(granted_scopes)}"
