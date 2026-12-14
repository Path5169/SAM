from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ModuleStatus(Enum):
    UNINITIALIZED = "uninitialized"
    ACTIVE = "active"
    SUSPENDED = "suspended"
    INACTIVE = "inactive"
    ERROR = "error"


@dataclass
class ModuleState:
    """Snapshot of a sensory module's current health and activity."""

    module_id: str
    status: ModuleStatus
    signals_emitted: int = 0
    last_signal_at: float | None = None
    error_message: str | None = None
