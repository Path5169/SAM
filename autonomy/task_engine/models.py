"""Data models for SAM's persistent TaskEngine."""
from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class TaskState(str, Enum):
    RECEIVED = "received"
    PLANNING = "planning"
    READY = "ready"
    EXECUTING = "executing"
    AWAITING_APPROVAL = "awaiting_approval"
    PAUSED = "paused"
    VERIFYING = "verifying"
    COMPLETED = "completed"
    PARTIALLY_COMPLETED = "partially_completed"
    FAILED = "failed"
    VERIFICATION_FAILED = "verification_failed"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"


class TaskPriority(str, Enum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    CRITICAL = "critical"


class VerificationLevel(str, Enum):
    NONE = "none"
    BASIC = "basic"
    CONFIRMED = "confirmed"
    VALIDATED = "validated"
    FULLY_VERIFIED = "fully_verified"


class ExecutionOutcomeClaim(str, Enum):
    ATTEMPTED = "attempted"
    APPARENTLY_SUCCESSFUL = "apparently_successful"
    INDEPENDENTLY_VERIFIED = "independently_verified"
    FULLY_VALIDATED = "fully_validated"


@dataclass
class ExecutionBudget:
    max_steps: int = 12
    timeout_seconds: float = 120.0
    retry_limit: int = 2
    max_tool_calls: int = 25


@dataclass
class VerificationEvidence:
    check_name: str
    passed: bool
    detail: str = ""
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TaskRecord:
    objective: str
    description: str = ""
    task_id: str = field(default_factory=lambda: f"task_{uuid.uuid4().hex[:12]}")
    status: TaskState = TaskState.RECEIVED
    priority: str = TaskPriority.NORMAL.value
    risk_level: str = "reversible"
    conversation_id: str | None = None
    execution_owner: str = "task_engine"
    checkpoint_id: str | None = None
    plan: dict[str, Any] = field(default_factory=dict)
    budget: dict[str, Any] = field(default_factory=dict)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    observed_result: str = ""
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value if isinstance(self.status, TaskState) else str(self.status)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaskRecord":
        raw_status = data.get("status", TaskState.RECEIVED.value)
        status = raw_status if isinstance(raw_status, TaskState) else TaskState(str(raw_status))
        return cls(
            task_id=str(data.get("task_id") or f"task_{uuid.uuid4().hex[:12]}"),
            objective=str(data.get("objective") or ""),
            description=str(data.get("description") or ""),
            status=status,
            priority=str(data.get("priority") or TaskPriority.NORMAL.value),
            risk_level=str(data.get("risk_level") or "reversible"),
            conversation_id=data.get("conversation_id"),
            execution_owner=str(data.get("execution_owner") or "task_engine"),
            checkpoint_id=data.get("checkpoint_id"),
            plan=dict(data.get("plan") or {}),
            budget=dict(data.get("budget") or {}),
            evidence=list(data.get("evidence") or []),
            observed_result=str(data.get("observed_result") or ""),
            error=data.get("error"),
            metadata=dict(data.get("metadata") or {}),
            created_at=float(data.get("created_at") or time.time()),
            updated_at=float(data.get("updated_at") or time.time()),
        )
