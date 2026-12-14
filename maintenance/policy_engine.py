"""Cleanup Policy Engine.

Supports configurable cleanup rules without requiring redesign when new
trigger types appear. Each policy is a small strategy object implementing
the CleanupPolicy protocol; the engine just asks each registered policy
whether it thinks a cleanup cycle should run.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Protocol, runtime_checkable

from .types import CleanupTriggerType, PolicyEvaluationResult


@dataclass
class PolicyContext:
    trigger: CleanupTriggerType
    now: datetime
    waste_backlog_size: int
    capacity_used_ratio: float  # 0.0 - 1.0
    sleep_window_open: bool
    last_run_at: datetime | None


@runtime_checkable
class CleanupPolicy(Protocol):
    name: str
    trigger: CleanupTriggerType

    def applies(self, context: PolicyContext) -> bool: ...


@dataclass
class TimeBasedPolicy:
    name: str
    minimum_interval: timedelta
    trigger: CleanupTriggerType = CleanupTriggerType.TIME_BASED

    def applies(self, context: PolicyContext) -> bool:
        if context.trigger is not self.trigger:
            return False
        if context.last_run_at is None:
            return True
        return context.now - context.last_run_at >= self.minimum_interval


@dataclass
class CapacityBasedPolicy:
    name: str
    capacity_threshold: float  # trigger once usage crosses this ratio
    trigger: CleanupTriggerType = CleanupTriggerType.CAPACITY_BASED

    def applies(self, context: PolicyContext) -> bool:
        if context.trigger is not self.trigger:
            return False
        return context.capacity_used_ratio >= self.capacity_threshold


@dataclass
class EventTriggeredPolicy:
    name: str
    minimum_backlog: int = 1
    trigger: CleanupTriggerType = CleanupTriggerType.EVENT_TRIGGERED

    def applies(self, context: PolicyContext) -> bool:
        if context.trigger is not self.trigger:
            return False
        return context.waste_backlog_size >= self.minimum_backlog


@dataclass
class SleepTriggeredPolicy:
    name: str
    trigger: CleanupTriggerType = CleanupTriggerType.SLEEP_TRIGGERED

    def applies(self, context: PolicyContext) -> bool:
        if context.trigger is not self.trigger:
            return False
        return context.sleep_window_open


@dataclass
class ManualPolicy:
    name: str
    trigger: CleanupTriggerType = CleanupTriggerType.MANUAL

    def applies(self, context: PolicyContext) -> bool:
        return context.trigger is self.trigger


class CleanupPolicyEngine:
    def __init__(self) -> None:
        self._policies: list[CleanupPolicy] = []

    def register_policy(self, policy: CleanupPolicy) -> None:
        self._policies.append(policy)

    def evaluate(self, context: PolicyContext) -> PolicyEvaluationResult:
        matched = [p.name for p in self._policies if p.applies(context)]
        if matched:
            return PolicyEvaluationResult(
                should_run=True,
                triggered_by=matched,
                reason=f"{len(matched)} policy(ies) authorized this cleanup cycle",
            )
        return PolicyEvaluationResult(
            should_run=False,
            triggered_by=[],
            reason="no registered policy authorized this trigger",
        )
