"""
SAM Memory System
=================
The memory component of SAM (Singular Autonomous Module).

Primary entry point: MemoryCore

    from memory import MemoryCore, RecallQuery, SalienceLevel

    mem = MemoryCore()
    mem.initialize()
"""
from .core.memory_core import MemoryCore
from .manager import (
    MemoryManager,
    UnifiedRecallItem,
    UnifiedRecallResult,
    WorkingContext,
)
from .core.models import (
    Association,
    ConsolidationReport,
    EpisodicTrace,
    ForgettingReport,
    MemoryHealthReport,
    MemoryStatus,
    MemoryTrace,
    MemoryType,
    ProceduralTrace,
    RecallQuery,
    RecallResult,
    RelationType,
    SalienceLevel,
    SemanticTrace,
    WorkingMemorySlot,
)
from .core.events import MemoryEvent, MemoryEventType

__all__ = [
    "MemoryCore",
    "MemoryManager",
    "UnifiedRecallResult",
    "UnifiedRecallItem",
    "WorkingContext",
    "RecallQuery",
    "RecallResult",
    "MemoryTrace",
    "EpisodicTrace",
    "SemanticTrace",
    "ProceduralTrace",
    "WorkingMemorySlot",
    "Association",
    "ConsolidationReport",
    "ForgettingReport",
    "MemoryHealthReport",
    "MemoryType",
    "MemoryStatus",
    "SalienceLevel",
    "RelationType",
    "MemoryEvent",
    "MemoryEventType",
]
