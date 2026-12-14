"""Cleanup-related signals the Maintenance System hands to the Nervous
System. The Maintenance System only emits; it does not route or subscribe.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto
from typing import Any

from .types import utc_now


class CleanupSignalType(Enum):
    CLEANUP_CYCLE_STARTED = auto()
    CLEANUP_CYCLE_COMPLETED = auto()
    WASTE_DETECTED = auto()
    ARCHIVE_CREATED = auto()
    RESOURCE_RECLAIMED = auto()
    HYGIENE_ALERT_RAISED = auto()


@dataclass(frozen=True, slots=True)
class CleanupSignal:
    signal_type: CleanupSignalType
    payload: dict[str, Any] = field(default_factory=dict)
    emitted_at: datetime = field(default_factory=utc_now)
