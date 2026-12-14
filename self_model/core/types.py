"""Shared vocabulary for the Self Model component.

These types describe SAM to itself. They carry no behavior beyond simple
derived properties: this module is a dictionary, not a mechanism. Every
field is a primitive, string-enum, or plain container so signals crossing
the Self Model boundary stay language-agnostic: the Threat Monitor and
Reflex Engine are TypeScript components, and nothing here assumes a Python-only
caller on the other side of the Event Bus.
"""

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Mapping


def utc_now() -> datetime:
    return datetime.now(timezone.utc)



# Identity


@dataclass(frozen=True, slots=True)
class IdentityRecord:
    application_name: str
    application_id: str
    instance_id: str
    version: str
    created_at: datetime
    boot_count: int = 0
    metadata: Mapping[str, Any] = field(default_factory=dict)



# Components


class ComponentHealth(str, Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    IMPAIRED = "impaired"
    OFFLINE = "offline"
    UNKNOWN = "unknown"


class ComponentStatus(str, Enum):
    ACTIVE = "active"
    IDLE = "idle"
    INITIALIZING = "initializing"
    DISABLED = "disabled"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class ComponentDescriptor:
    component_id: str
    display_name: str
    category: str = "core"


@dataclass(slots=True)
class ComponentRecord:
    descriptor: ComponentDescriptor
    health: ComponentHealth = ComponentHealth.UNKNOWN
    status: ComponentStatus = ComponentStatus.INITIALIZING
    dependencies: frozenset[str] = field(default_factory=frozenset)
    last_report_at: datetime | None = None
    last_reason: str | None = None



# Capabilities


@dataclass(slots=True)
class CapabilityDescriptor:
    capability_id: str
    component_id: str
    description: str
    category: str = "general"
    enabled: bool = True



# Limitations


class LimitationSeverity(str, Enum):
    INFO = "info"
    ADVISORY = "advisory"
    RESTRICTED = "restricted"
    BLOCKING = "blocking"


@dataclass(slots=True)
class LimitationDescriptor:
    limitation_id: str
    description: str
    source_component: str
    severity: LimitationSeverity = LimitationSeverity.ADVISORY
    related_capability_id: str | None = None



# State (two independent axes: what SAM is doing, how well it's doing it)


class ActivityState(str, Enum):
    AWAKE = "awake"
    IDLE = "idle"
    BUSY = "busy"
    SLEEPING = "sleeping"
    RECOVERING = "recovering"
    RESTRICTED = "restricted"
    SHUTTING_DOWN = "shutting_down"
    UNKNOWN = "unknown"


class HealthState(str, Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    IMPAIRED = "impaired"
    CRITICAL = "critical"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class StateSignal:
    source_component: str
    dimension: str  # "activity" | "health"
    value: str
    reason: str | None = None
    observed_at: datetime = field(default_factory=utc_now)


@dataclass(frozen=True, slots=True)
class StateSnapshot:
    activity: ActivityState
    health: HealthState
    updated_at: datetime
    activity_source: str | None = None
    health_source: str | None = None



# Resources


@dataclass(slots=True)
class ResourceReading:
    resource_id: str
    kind: str
    capacity: float
    used: float
    unit: str
    source_component: str
    observed_at: datetime = field(default_factory=utc_now)

    @property
    def utilization(self) -> float:
        if self.capacity <= 0:
            return 0.0
        return min(self.used / self.capacity, 1.0)



# Lifecycle


class LifecyclePhase(str, Enum):
    UNINITIALIZED = "uninitialized"
    INITIALIZING = "initializing"
    ACTIVE = "active"
    SUSPENDED = "suspended"
    RESUMING = "resuming"
    SHUTTING_DOWN = "shutting_down"
    TERMINATED = "terminated"


def new_id() -> str:
    return str(uuid.uuid4())
