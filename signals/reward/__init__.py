"""SAM :: Reward.

Public entry points are re-exported here so the rest of the application can
do `from signals.reward import RewardCore, OutcomeReport, ...` without
needing to know the internal module layout.
"""
from .assessment import AssessmentResult, LevelThresholds, RewardAssessmentEngine
from .categories import RewardCategory, RewardCategoryRegistry
from .core import LifecycleState, RewardCore
from .decay import DecayPolicy, RewardDecayEngine
from .diagnostics import CategoryStats, RewardDiagnostics, SuccessReport, TrendReport
from .generator import RewardGenerator
from .interfaces import (
    FutureSelfModelRewardQuery,
    FutureSleepConsolidationHook,
    LifecycleParticipant,
    RewardAwarenessSink,
    SignalPropagator,
)
from .lifecycle import RewardSystemLifecycle
from .persistence import InMemoryRewardRepository, JSONFileRewardRepository, RewardRepository
from .reinforcement import ReinforcementEntry, ReinforcementTracker
from .types import (
    OutcomeReport,
    Provenance,
    RewardAwarenessNotification,
    RewardLevel,
    RewardSignal,
    SourceComponent,
)

__all__ = [
    "AssessmentResult",
    "LevelThresholds",
    "RewardAssessmentEngine",
    "RewardCategory",
    "RewardCategoryRegistry",
    "LifecycleState",
    "RewardCore",
    "DecayPolicy",
    "RewardDecayEngine",
    "CategoryStats",
    "RewardDiagnostics",
    "SuccessReport",
    "TrendReport",
    "RewardGenerator",
    "FutureSelfModelRewardQuery",
    "FutureSleepConsolidationHook",
    "LifecycleParticipant",
    "RewardAwarenessSink",
    "SignalPropagator",
    "RewardSystemLifecycle",
    "InMemoryRewardRepository",
    "JSONFileRewardRepository",
    "RewardRepository",
    "ReinforcementEntry",
    "ReinforcementTracker",
    "OutcomeReport",
    "Provenance",
    "RewardAwarenessNotification",
    "RewardLevel",
    "RewardSignal",
    "SourceComponent",
]
