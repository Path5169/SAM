"""Core data types and enumerations shared across the Security module.

Every other module in this package builds on these primitives. Nothing here
makes decisions: it only defines the shapes that decisions are made about
and recorded in.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class TrustLevel(StrEnum):
    TRUSTED = "trusted"
    VERIFIED = "verified"
    LIMITED = "limited"
    RESTRICTED = "restricted"
    BLOCKED = "blocked"


_TRUST_ORDER: dict[TrustLevel, int] = {
    TrustLevel.BLOCKED: 0,
    TrustLevel.RESTRICTED: 1,
    TrustLevel.LIMITED: 2,
    TrustLevel.VERIFIED: 3,
    TrustLevel.TRUSTED: 4,
}


def trust_meets_minimum(level: TrustLevel, minimum: TrustLevel) -> bool:
    """True if `level` is at least as trusted as `minimum`."""
    return _TRUST_ORDER[level] >= _TRUST_ORDER[minimum]


class ExposureLevel(StrEnum):
    PUBLIC = "public"
    LIMITED = "limited"
    PROTECTED = "protected"
    PRIVATE = "private"


class BoundaryDirection(StrEnum):
    INBOUND = "inbound"
    OUTBOUND = "outbound"


class InteractionOutcome(StrEnum):
    APPROVED = "approved"
    DENIED = "denied"
    ERROR = "error"


class LifecycleState(StrEnum):
    DORMANT = "dormant"
    INITIALIZING = "initializing"
    ACTIVE = "active"
    SUSPENDED = "suspended"
    SHUTTING_DOWN = "shutting_down"
    OFFLINE = "offline"


class SourceType(StrEnum):
    USER = "user"
    APPLICATION = "application"
    PLUGIN = "plugin"
    SERVICE = "service"
    DEVICE = "device"
    EXTERNAL_SYSTEM = "external_system"
    INTERNAL_COMPONENT = "internal_component"


def _new_id() -> str:
    return uuid.uuid4().hex


@dataclass(slots=True)
class AccessRequest:
    source_id: str
    source_type: SourceType
    capability: str
    direction: BoundaryDirection
    request_id: str = field(default_factory=_new_id)
    claimed_trust: TrustLevel | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


@dataclass(slots=True)
class AccessDecision:
    request_id: str
    approved: bool
    reason: str
    evaluated_trust: TrustLevel
    source_id: str = ""
    timestamp: float = field(default_factory=time.time)


@dataclass(slots=True)
class ExposureQuery:
    resource_id: str
    requester_id: str
    requester_trust: TrustLevel


@dataclass(slots=True)
class ExposureDecision:
    resource_id: str
    visible: bool
    exposure_level: ExposureLevel
    reason: str


@dataclass(slots=True)
class TrustRecord:
    source_id: str
    level: TrustLevel = TrustLevel.RESTRICTED
    score: float = 0.0
    successful_interactions: int = 0
    denied_interactions: int = 0
    violations: int = 0
    last_updated: float = field(default_factory=time.time)


@dataclass(slots=True)
class BoundaryEvent:
    direction: BoundaryDirection
    outcome: InteractionOutcome
    source_id: str
    detail: str
    timestamp: float = field(default_factory=time.time)


@dataclass(slots=True)
class BoundaryViolation:
    source_id: str
    severity: int  # 1 (low) .. 5 (critical)
    description: str
    timestamp: float = field(default_factory=time.time)
