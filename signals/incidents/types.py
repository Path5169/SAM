"""Shared vocabulary for the Incident Signals.

These enums are the small, stable set of concepts every other module speaks in.
Keeping them in one place is what lets the Incident Signals add new pain categories
or escalation targets later without touching the modules that already work.
"""

from __future__ import annotations

from enum import Enum, IntEnum


class Severity(IntEnum):
    """Ordered intensity of a pain condition.

    IntEnum is used deliberately: severities must be comparable (>=, max(), +1)
    when computing escalation thresholds and persistence-driven intensification.
    """

    NONE = 0
    NOTICE = 1
    MILD = 2
    MODERATE = 3
    SEVERE = 4
    CRITICAL = 5


class PainCategory(str, Enum):
    """Origin classification for a pain condition.

    New categories can be added here without any other module changing, since
    nothing downstream branches on an exhaustive list of categories -- they only
    branch on Severity and persistence.
    """

    OPERATIONAL = "operational"
    THREAT = "threat"
    EXCHANGE = "exchange"
    RESOURCE = "resource"
    STRUCTURAL = "structural"


class PainStatus(str, Enum):
    """Lifecycle state of a single tracked pain condition (a PainState)."""

    ACTIVE = "active"
    ESCALATED = "escalated"
    RECOVERING = "recovering"
    RESOLVED = "resolved"


class EscalationTarget(str, Enum):
    """Components or subsystems the Escalation Framework may notify.

    The Incident Signals never calls these components' real implementations directly in
    this package -- it only defines what it would tell them, through the
    Protocol interfaces in escalation/sinks.py.
    """

    BRAIN = "brain"
    HEART = "health_supervisor"
    ENDOCRINE = "endocrine"
    DIAGNOSTICS = "diagnostics"


class UrgencyLevel(str, Enum):
    """Advisory attention level produced by the Priority Influence Layer.

    This is a recommendation, not a directive -- the Brain and Reflex Engine decide
    what, if anything, to do with it.
    """

    ROUTINE = "routine"
    ELEVATED = "elevated"
    URGENT = "urgent"
    IMMEDIATE = "immediate"


class ApplicationLifecycleState(str, Enum):
    """Lifecycle phase of the application as a whole, as communicated by the HealthSupervisor."""

    UNINITIALIZED = "uninitialized"
    INITIALIZED = "initialized"
    ACTIVE = "active"
    SUSPENDED = "suspended"
    SHUTDOWN = "shutdown"
