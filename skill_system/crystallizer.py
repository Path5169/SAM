"""skill_system/crystallizer.py

Workflow-Learning & Skill-Compilation Pipeline (Phase 8B).

Observes repeated successful TaskEngine workflows, extracts deterministic
tool sequences, parameterizes variable inputs, tests candidate skills in
isolation, and stages them for explicit user approval before registration.
Never executes LLM-generated arbitrary scripts as trusted capabilities.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from autonomy.task_engine.models import TaskRecord, TaskState
from security.permission_engine import CapabilityTier, PermissionEngine, PolicyDecisionOutcome

_log = logging.getLogger("sam.skill_system.crystallizer")


@dataclass
class SkillExecutionRecord:
    timestamp: float
    succeeded: bool
    duration_s: float
    detail: str = ""


@dataclass
class CrystallizedSkill:
    skill_id: str
    name: str
    description: str
    version: str = "1.0.0"
    inputs: dict[str, str] = field(default_factory=dict)   # param_name -> type/desc
    outputs: dict[str, str] = field(default_factory=dict)
    preconditions: list[str] = field(default_factory=list)
    required_permissions: list[str] = field(default_factory=list)
    steps: list[dict[str, Any]] = field(default_factory=list)
    failure_handling: str = "Abort remaining steps, preserve checkpoint, and report failure"
    verification: dict[str, Any] = field(default_factory=dict)
    approved: bool = False
    isolated_test_passed: bool = False
    execution_history: list[SkillExecutionRecord] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "inputs": dict(self.inputs),
            "outputs": dict(self.outputs),
            "preconditions": list(self.preconditions),
            "required_permissions": list(self.required_permissions),
            "steps": list(self.steps),
            "failure_handling": self.failure_handling,
            "verification": dict(self.verification),
            "approved": self.approved,
            "isolated_test_passed": self.isolated_test_passed,
            "execution_history": [r.__dict__ for r in self.execution_history],
            "created_at": self.created_at,
        }


def _workflow_signature(steps: list[dict[str, Any]]) -> str:
    tools = [str(s.get("target") or "") for s in steps if s.get("action_type") == "tool" and s.get("target")]
    raw = "->".join(tools)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


class SkillCrystallizer:
    """Extracts, tests, and manages parameterized reusable workflow skills."""

    def __init__(self, *, store_path: Path | None = None) -> None:
        self.store_path = store_path
        self._skills: dict[str, CrystallizedSkill] = {}
        if self.store_path and self.store_path.is_file():
            self._load()

    def _save(self) -> None:
        if not self.store_path:
            return
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        data = {sid: sk.to_dict() for sid, sk in self._skills.items()}
        self.store_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def _load(self) -> None:
        if not self.store_path or not self.store_path.is_file():
            return
        try:
            raw = json.loads(self.store_path.read_text(encoding="utf-8"))
            for sid, item in raw.items():
                hist = [SkillExecutionRecord(**h) for h in item.pop("execution_history", [])]
                self._skills[sid] = CrystallizedSkill(**item, execution_history=hist)
        except Exception as exc:
            _log.warning("Failed to load crystallized skills from %s: %s", self.store_path, exc)

    def detect_repeated_workflows(
        self,
        tasks: list[TaskRecord],
        *,
        min_occurrences: int = 2,
    ) -> list[list[TaskRecord]]:
        """Group completed tasks sharing an identical deterministic tool sequence."""
        buckets: dict[str, list[TaskRecord]] = {}
        for t in tasks:
            if t.status != TaskState.COMPLETED:
                continue
            steps = (t.plan or {}).get("steps", [])
            tool_steps = [s for s in steps if s.get("action_type") == "tool" and s.get("target")]
            if not tool_steps:
                continue
            sig = _workflow_signature(tool_steps)
            buckets.setdefault(sig, []).append(t)
        return [group for group in buckets.values() if len(group) >= min_occurrences]

    def compile_candidate(
        self,
        tasks: list[TaskRecord],
        *,
        name: str,
        description: str,
        tool_registry: Any | None = None,
    ) -> CrystallizedSkill:
        """Compile a repeated task group into a parameterized, unapproved candidate skill."""
        if not tasks:
            raise ValueError("Cannot compile skill from empty task list")

        sample = tasks[0]
        raw_steps = [s for s in (sample.plan or {}).get("steps", []) if s.get("action_type") == "tool"]
        inputs: dict[str, str] = {}
        compiled_steps: list[dict[str, Any]] = []
        perms: list[str] = []

        for idx, step in enumerate(raw_steps):
            target = str(step.get("target") or "")
            params = dict(step.get("parameters") or {})
            param_template: dict[str, Any] = {}

            # Detect parameters that vary across runs and extract them as skill inputs
            for k, v in params.items():
                other_vals = {
                    str(((t.plan or {}).get("steps", [])[idx].get("parameters") or {}).get(k, v))
                    for t in tasks
                    if idx < len((t.plan or {}).get("steps", []))
                }
                if len(other_vals) > 1:
                    var_name = f"step{idx + 1}_{k}"
                    inputs[var_name] = f"string (parameterized from {k})"
                    param_template[k] = f"{{{var_name}}}"
                else:
                    param_template[k] = v

            if tool_registry is not None and hasattr(tool_registry, "get"):
                spec = tool_registry.get(target)
                if spec is not None:
                    rt = getattr(spec, "risk_tier", "reversible")
                    if rt not in perms:
                        perms.append(f"{target}:{rt}")

            compiled_steps.append({
                "step_id": f"skill-step-{idx + 1}",
                "action_type": "tool",
                "target": target,
                "parameters": param_template,
            })

        sig = _workflow_signature(raw_steps)
        skill_id = f"cskill_{sig}"
        skill = CrystallizedSkill(
            skill_id=skill_id,
            name=name,
            description=description,
            inputs=inputs,
            outputs={"result": "Final step output + verification evidence"},
            preconditions=["Required tools registered in ToolRegistry"],
            required_permissions=perms,
            steps=compiled_steps,
            verification={"success_criteria": list((sample.plan or {}).get("success_criteria", []))},
            approved=False,
            isolated_test_passed=False,
        )
        self._skills[skill_id] = skill
        self._save()
        return skill

    async def test_in_isolation(
        self,
        skill_id: str,
        *,
        sample_inputs: dict[str, Any],
        tool_registry: Any,
        permission_engine: PermissionEngine | None = None,
    ) -> bool:
        """Test a candidate skill against an isolated ToolRegistry & PermissionEngine."""
        skill = self._skills.get(skill_id)
        if not skill:
            raise KeyError(f"Unknown skill: {skill_id}")

        t0 = time.perf_counter()
        try:
            for step in skill.steps:
                target = step["target"]
                spec = tool_registry.get(target)
                if spec is None:
                    raise RuntimeError(f"Missing tool '{target}' in isolated registry")

                resolved_params = self._bind_params(step.get("parameters", {}), sample_inputs)
                if permission_engine is not None:
                    decision = permission_engine.evaluate(spec, resolved_params)
                    if decision.outcome == PolicyDecisionOutcome.DENY:
                        raise PermissionError(decision.reason)

                res = spec.fn(**resolved_params)
                if hasattr(res, "__await__"):
                    await res

            skill.isolated_test_passed = True
            skill.execution_history.append(SkillExecutionRecord(
                timestamp=time.time(),
                succeeded=True,
                duration_s=time.perf_counter() - t0,
                detail="Isolated validation passed",
            ))
            self._save()
            return True
        except Exception as exc:
            skill.isolated_test_passed = False
            skill.execution_history.append(SkillExecutionRecord(
                timestamp=time.time(),
                succeeded=False,
                duration_s=time.perf_counter() - t0,
                detail=f"Isolated validation failed: {exc}",
            ))
            self._save()
            return False

    def approve_skill(self, skill_id: str, *, memory_manager: Any | None = None) -> CrystallizedSkill:
        """Approve a tested skill for reuse; refuses if isolated test has not passed."""
        skill = self._skills.get(skill_id)
        if not skill:
            raise KeyError(f"Unknown skill: {skill_id}")
        if not skill.isolated_test_passed:
            raise RuntimeError(f"Skill '{skill_id}' must pass isolated testing before approval")
        skill.approved = True
        self._save()
        if memory_manager is not None and hasattr(memory_manager, "learn_skill"):
            memory_manager.learn_skill(
                skill_name=skill.name,
                steps=skill.steps,
                preconditions={"required": skill.preconditions},
                postconditions=skill.verification,
                domain="crystallized_workflow",
            )
        return skill

    @staticmethod
    def _bind_params(template: dict[str, Any], inputs: dict[str, Any]) -> dict[str, Any]:
        bound: dict[str, Any] = {}
        for k, v in template.items():
            if isinstance(v, str) and v.startswith("{") and v.endswith("}"):
                key = v[1:-1]
                if key not in inputs:
                    raise KeyError(f"Missing required skill input '{key}'")
                bound[k] = inputs[key]
            else:
                bound[k] = v
        return bound

    def get(self, skill_id: str) -> CrystallizedSkill | None:
        return self._skills.get(skill_id)
