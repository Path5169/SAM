"""SAM's Self Model component.

The application's internal mirror: identity, capability awareness,
limitation awareness, component awareness, state awareness, resource
awareness, structured self-reflection, and self-diagnostics. The Self
Model represents the application to itself: it never thinks, plans, or
generates goals on the application's behalf.
"""

from self_model.core.self_core import SelfCore
from self_model.core.types import (
    ActivityState,
    CapabilityDescriptor,
    HealthState,
    IdentityRecord,
    LifecyclePhase,
    LimitationDescriptor,
    LimitationSeverity,
    ComponentDescriptor,
    ComponentHealth,
    ComponentRecord,
    ComponentStatus,
    ResourceReading,
    StateSignal,
    StateSnapshot,
)
from self_model.reflection.self_reflection_interface import SelfReport

__all__ = [
    "SelfCore",
    "SelfReport",
    "ActivityState",
    "HealthState",
    "LifecyclePhase",
    "LimitationSeverity",
    "ComponentHealth",
    "ComponentStatus",
    "IdentityRecord",
    "CapabilityDescriptor",
    "LimitationDescriptor",
    "ComponentDescriptor",
    "ComponentRecord",
    "ResourceReading",
    "StateSignal",
    "StateSnapshot",
]

__version__ = "0.1.0"
