"""Maintenance System component package for SAM.

Public surface for other components and for the HealthSupervisor's lifecycle wiring.
"""

from .core import MaintenanceCore
from .events import CleanupSignal, CleanupSignalType
from .interfaces import (
    ArchivableSource,
    ArchiveStorageBackend,
    LifecycleParticipant,
    PainSignalSource,
    RemovableWasteSource,
    ResourceOwner,
    SignalEmitter,
    SleepWindowProvider,
    WasteSource,
)
from .types import (
    ArchiveEntry,
    CleanupDisposition,
    CleanupOutcome,
    CleanupTask,
    CleanupTriggerType,
    HygieneAlert,
    HygieneRiskLevel,
    HygieneSnapshot,
    ReclamationCandidate,
    ReclamationOutcome,
    RetentionPolicy,
    WasteCandidate,
    WasteCategory,
    WastePriority,
)

__all__ = [
    "MaintenanceCore",
    "ArchiveEntry",
    "CleanupDisposition",
    "CleanupOutcome",
    "CleanupTask",
    "CleanupTriggerType",
    "HygieneAlert",
    "HygieneRiskLevel",
    "HygieneSnapshot",
    "ReclamationCandidate",
    "ReclamationOutcome",
    "RetentionPolicy",
    "WasteCandidate",
    "WasteCategory",
    "WastePriority",
    "ArchivableSource",
    "ArchiveStorageBackend",
    "LifecycleParticipant",
    "PainSignalSource",
    "RemovableWasteSource",
    "ResourceOwner",
    "SignalEmitter",
    "SleepWindowProvider",
    "WasteSource",
    "CleanupSignal",
    "CleanupSignalType",
]
