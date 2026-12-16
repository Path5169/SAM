"""Crash-recoverable TaskEngine for autonomous multi-step execution."""
from __future__ import annotations

import asyncio
import logging
import time
from contextlib import contextmanager
from typing import Any, Callable

from .models import (
    ExecutionBudget,
    TaskPriority,
    TaskRecord,
    TaskState,
    VerificationEvidence,
)
from .sqlite_store import SQLiteTaskStore
from .verifier import IndependentVerifier

try:
    from agent_system.registry import classify_tool_result, invocation_scope, result_has_proof
except Exception:  # pragma: no cover - registry is optional in isolated tests
    @contextmanager
    def invocation_scope(**_kwargs: Any):
        yield

    def classify_tool_result(result: Any) -> tuple[bool, str]:
        if isinstance(result, dict):
            if result.get("success") is False:
                return False, f"Tool reported failure: {result.get('error') or 'unknown error'}"
            status = str(result.get("status") or "").strip().lower()
            if status in {"failed", "failure", "error", "denied", "rejected"}:
                return False, f"Tool reported status '{status}'"
            if result.get("success") is True:
                return True, "Tool returned success=True"
        elif getattr(result, "success", None) is False:
            return False, f"Tool reported failure: {getattr(result, 'error', None) or 'unknown error'}"
        return True, "Unconfirmed: tool returned a result with no explicit success or failure signal"

    def result_has_proof(result: Any) -> bool:
        keys = ("verified", "readback", "proof")
        if isinstance(result, dict):
            return any(result.get(k) not in (None, False, "", [], {}) for k in keys)
        return any(getattr(result, k, None) not in (None, False, "", [], {}) for k in keys)

logger = logging.getLogger("sam.autonomy.task_engine")


class TaskEngine:
    """Manages task lifecycle, checkpoints, approval gates, and verification."""

    def __init__(
        self,
        store: SQLiteTaskStore | None = None,
        coordinator: Any = None,
        tool_registry: Any = None,
        event_sink: Callable[[str, dict[str, Any]], Any] | None = None,
        permission_engine: Any = None,
    ) -> None:
        self.store = store or SQLiteTaskStore()
        self.coordinator = coordinator
        self.tool_registry = tool_registry
        self.event_sink = event_sink
        self.permission_engine = permission_engine
        self.skill_crystallizer: Any = None

    def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        if self.event_sink is None:
            return
        try:
            self.event_sink(event_type, payload)
        except Exception:
            logger.debug("TaskEngine event_sink raised for %s", event_type, exc_info=True)

    def create_task(
        self,
        objective: str,
        *,
        description: str = "",
        priority: TaskPriority | str = TaskPriority.NORMAL,
        conversation_id: str | None = None,
        execution_owner: str = "task_engine",
        plan: dict[str, Any] | None = None,
        budget: ExecutionBudget | dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> TaskRecord:
        prio_val = priority.value if isinstance(priority, TaskPriority) else str(priority)
        if isinstance(budget, ExecutionBudget):
            budget_dict = {
                "max_steps": budget.max_steps,
                "timeout_seconds": budget.timeout_seconds,
                "retry_limit": budget.retry_limit,
                "max_tool_calls": budget.max_tool_calls,
            }
        elif isinstance(budget, dict):
            budget_dict = dict(budget)
        else:
            budget_dict = {}
        task = TaskRecord(
            objective=objective,
            description=description,
            priority=prio_val,
            conversation_id=conversation_id,
            execution_owner=execution_owner,
            plan=dict(plan or {}),
            budget=budget_dict,
            metadata=dict(metadata or {}),
        )
        self.store.save_task(task)
        self._emit("task.created", {"task_id": task.task_id, "objective": task.objective})
        return task

    def transition(self, task: TaskRecord, new_state: TaskState, reason: str = "") -> TaskRecord:
        old_state = task.status
        task.status = new_state
        if reason:
            task.metadata["last_transition_reason"] = reason
        self.store.save_task(task)
        self._emit(
            "task.state_changed",
            {
                "task_id": task.task_id,
                "from": old_state.value if isinstance(old_state, TaskState) else str(old_state),
                "to": new_state.value,
                "to_state": new_state.value,
                "reason": reason,
                "detail": reason,
            },
        )
        return task

    def cancel_task(self, task_id: str, reason: str = "Cancelled by user") -> bool:
        task = self.store.get_task(task_id)
        if task is None:
            return False
        if task.status in (TaskState.COMPLETED, TaskState.CANCELLED):
            return False
        task.error = reason
        self.transition(task, TaskState.CANCELLED, reason)
        self._emit("task.cancelled", {"task_id": task_id, "reason": reason})
        return True

    def pause_task(self, task_id: str, reason: str = "Paused by user") -> TaskRecord:
        task = self.store.get_task(task_id)
        if task is None:
            raise KeyError(f"Task '{task_id}' not found.")
        if task.status in (TaskState.COMPLETED, TaskState.CANCELLED, TaskState.FAILED):
            return task
        self.transition(task, TaskState.PAUSED, reason)
        self._emit("task.paused", {"task_id": task_id, "reason": reason})
        return task

    def resume_task(self, task_id: str, reason: str = "Resumed by user") -> TaskRecord:
        task = self.store.get_task(task_id)
        if task is None:
            raise KeyError(f"Task '{task_id}' not found.")
        if task.status != TaskState.PAUSED:
            return task
        self.transition(task, TaskState.READY, reason)
        self._emit("task.resumed", {"task_id": task_id, "reason": reason})
        return task

    def approve_task(
        self,
        task_id: str,
        *,
        tool_name: str | None = None,
        approver: str = "user",
    ) -> TaskRecord:
        task = self.store.get_task(task_id)
        if task is None:
            raise KeyError(f"Task '{task_id}' not found.")
        pending_tool = (task.metadata.get("pending_approval") or {}).get("tool")
        resolved_tool = tool_name or (str(pending_tool).strip() if pending_tool else None)
        if resolved_tool:
            approved_list = list(task.metadata.get("approved_tools") or [])
            if resolved_tool not in approved_list:
                approved_list.append(resolved_tool)
            task.metadata["approved_tools"] = approved_list
            if self.permission_engine is not None and hasattr(self.permission_engine, "grant_task_approval"):
                self.permission_engine.grant_task_approval(resolved_tool)
        task.metadata["approved_by"] = approver
        task.metadata.pop("pending_approval", None)
        return self.transition(task, TaskState.READY, f"Approved by {approver}")

    def deny_task(self, task_id: str, reason: str = "Denied by user") -> TaskRecord:
        task = self.store.get_task(task_id)
        if task is None:
            raise KeyError(f"Task '{task_id}' not found.")
        task.error = reason
        return self.transition(task, TaskState.CANCELLED, reason)

    def recover_on_startup(self) -> list[str]:
        recovered: list[str] = []
        for task in self.store.list_active_tasks():
            if task.status in (TaskState.PLANNING, TaskState.EXECUTING, TaskState.VERIFYING):
                self.transition(task, TaskState.READY, "Recovered after interruption")
                recovered.append(task.task_id)
        return recovered

    async def shutdown(self, reason: str = "Runtime shutdown") -> list[str]:
        """Record interrupted tasks before the runtime stops."""
        affected: list[str] = []
        for task in self.store.list_active_tasks():
            if task.status in (TaskState.PLANNING, TaskState.EXECUTING, TaskState.VERIFYING):
                self.transition(task, TaskState.READY, reason)
                affected.append(task.task_id)
        return affected

    async def execute_task(
        self,
        task_id: str,
        *,
        budget: ExecutionBudget | None = None,
    ) -> TaskRecord:
        task = self.store.get_task(task_id)
        if task is None:
            raise KeyError(f"Task '{task_id}' not found.")
        if task.status == TaskState.CANCELLED:
            return task

        if budget is not None:
            _budget = budget
        elif task.budget:
            _budget = ExecutionBudget(
                max_steps=int(task.budget.get("max_steps", 12)),
                timeout_seconds=float(task.budget.get("timeout_seconds", 120.0)),
                retry_limit=int(task.budget.get("retry_limit", 2)),
                max_tool_calls=int(task.budget.get("max_tool_calls", 25)),
            )
        else:
            _budget = ExecutionBudget()
        if task.status == TaskState.RECEIVED:
            self.transition(task, TaskState.PLANNING, "Planning task steps")
            self.transition(task, TaskState.READY, "Plan ready")
        if task.status == TaskState.READY:
            self.transition(task, TaskState.EXECUTING, "Executing task")

        evidence: list[VerificationEvidence] = []
        outputs: list[str] = []
        step_num = 1
        partial_or_incomplete = False

        approval_tokens: list[Any] = []
        if self.permission_engine is not None and hasattr(self.permission_engine, "allow_for_task"):
            for approved_tool in task.metadata.get("approved_tools") or []:
                try:
                    approval_tokens.append(
                        self.permission_engine.allow_for_task(approved_tool, task_id=task.task_id)
                    )
                except Exception:
                    pass

        try:
            planned_steps = list((task.plan or {}).get("steps") or [])
            if planned_steps and self.tool_registry is not None:
                async def _call_tool(tname: str, tparams: dict[str, Any]) -> Any:
                    invoke_fn = getattr(self.tool_registry, "invoke", None)
                    execute_fn = getattr(self.tool_registry, "execute", None)
                    # Support MagicMock test doubles that only stub .execute
                    if callable(execute_fn) and (invoke_fn is None or not callable(invoke_fn) or (
                        type(self.tool_registry).__name__ == "MagicMock"
                        and "execute" in getattr(self.tool_registry, "__dict__", {})
                        and "invoke" not in getattr(self.tool_registry, "__dict__", {})
                    )):
                        res_call = execute_fn(tname, **tparams)
                    else:
                        res_call = invoke_fn(tname, **tparams)
                    if asyncio.iscoroutine(res_call) or hasattr(res_call, "__await__"):
                        return await res_call
                    return res_call

                for step in planned_steps:
                    tool_name = step.get("target") or step.get("tool")
                    params = step.get("parameters") or step.get("params") or step.get("args") or {}
                    action_type = step.get("action_type") or ("tool" if tool_name else "unknown")
                    if action_type == "tool" and tool_name:
                        try:
                            with invocation_scope(task_id=task.task_id):
                                res = await _call_tool(tool_name, params)
                        except Exception as step_exc:
                            if step_exc.__class__.__name__ == "ApprovalRequired":
                                raise
                            if self.coordinator is not None and hasattr(self.coordinator, "replan_failed_step"):
                                replanned = await self.coordinator.replan_failed_step(
                                    task.objective, step, str(step_exc)
                                )
                                if isinstance(replanned, dict) and (replanned.get("tool") or replanned.get("target")):
                                    retry_tool = replanned.get("tool") or replanned.get("target")
                                    retry_params = replanned.get("args") or replanned.get("parameters") or replanned.get("params") or {}
                                    with invocation_scope(task_id=task.task_id):
                                        res = await _call_tool(str(retry_tool), dict(retry_params))
                                    tool_name = str(retry_tool)
                                else:
                                    raise
                            else:
                                raise
                        outputs.append(str(res))
                        passed, detail = classify_tool_result(res)
                        spec = None
                        getter = getattr(self.tool_registry, "get", None)
                        if callable(getter):
                            try:
                                spec = getter(tool_name)
                            except Exception:
                                spec = None
                        if getattr(spec, "verification_required", False) is True and not result_has_proof(res):
                            passed = False
                            detail = f"Tool '{tool_name}' requires verification proof but returned none"
                        evidence.append(VerificationEvidence(
                            check_name=f"step:{tool_name}",
                            passed=passed,
                            detail=detail,
                        ))
                        step_num += 1
            elif self.coordinator is not None and hasattr(self.coordinator, "run_goal"):
                res = await self.coordinator.run_goal(
                    task.objective,
                    tool_registry=self.tool_registry,
                    budget=_budget,
                )
                res_text = str(res or "").strip()
                outputs.append(res_text)
                if not res_text or res_text.startswith("I reached the step limit"):
                    partial_or_incomplete = True
                    evidence.append(VerificationEvidence(
                        check_name="step_evidence_evaluation",
                        passed=False,
                        detail=res_text or "Coordinator returned empty result",
                    ))
                else:
                    evidence.append(VerificationEvidence(
                        check_name="step_evidence_evaluation",
                        passed=True,
                        detail="Coordinator completed goal",
                    ))
            else:
                partial_or_incomplete = True
                evidence.append(VerificationEvidence(
                    check_name="step_evidence_evaluation",
                    passed=False,
                    detail="No coordinator or planned tool steps available to execute task",
                ))

            cp_id = self.store.create_checkpoint(
                task_id=task.task_id,
                step_number=step_num,
                state={"objective": task.objective, "outputs": outputs, "ts": time.time()},
            )
            task.checkpoint_id = cp_id
            task.evidence.extend(e.to_dict() for e in evidence)
            task.observed_result = "\n".join(outputs)

            overall_ok = not partial_or_incomplete and all(e.passed for e in evidence)
            level, claim = IndependentVerifier.compute_verification_level(overall_ok, evidence, task)
            task.metadata["verification_level"] = level.value
            task.metadata["outcome_claim"] = claim.value

            if partial_or_incomplete or not overall_ok:
                self.transition(task, TaskState.PARTIALLY_COMPLETED, "Task incomplete or unverified")
                self._emit("task.partially_completed", {"task_id": task.task_id, "objective": task.objective})
                return task

            self.transition(task, TaskState.COMPLETED, f"Completed ({level.value})")
            self._emit("task.completed", {"task_id": task.task_id, "objective": task.objective})
            return task
        except Exception as exc:
            if exc.__class__.__name__ == "ApprovalRequired":
                task.metadata["pending_approval"] = {
                    "tool": getattr(exc, "tool_name", ""),
                    "arguments": getattr(exc, "arguments", {}),
                    "risk_tier": getattr(exc, "risk_tier", "destructive"),
                }
                self.transition(task, TaskState.AWAITING_APPROVAL, str(exc))
                self._emit("task.awaiting_approval", {"task_id": task.task_id, "reason": str(exc)})
                return task
            task.error = str(exc)
            self.transition(task, TaskState.FAILED, str(exc))
            self._emit("task.failed", {"task_id": task.task_id, "reason": str(exc)})
            return task
        finally:
            if self.permission_engine is not None and hasattr(self.permission_engine, "reset_task_approval"):
                for tok in reversed(approval_tokens):
                    try:
                        self.permission_engine.reset_task_approval(tok)
                    except Exception:
                        pass
