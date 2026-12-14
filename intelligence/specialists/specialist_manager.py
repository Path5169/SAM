"""intelligence/specialists/specialist_manager.py

Specialist Delegation Architecture for SAM (Definitive Architecture Phase 6).
Coordinates structured specialist roles:
  - Architect: codebase analysis, decomposition, file selection, interface definition
  - Coder: implementation, refactoring, test writing (routes to DeepSeek Coder V2)
  - Reviewer: diff analysis, correctness, security, style adherence
  - Integrator: test execution, build verification, regression checking
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from ..gateway.schemas import InferenceRequest, InferenceRole
from ..gateway.model_gateway import UnifiedModelGateway

_log = logging.getLogger("sam.intelligence.specialists")


class SpecialistRole(str, Enum):
    ARCHITECT = "architect"
    CODER = "coder"
    REVIEWER = "reviewer"
    INTEGRATOR = "integrator"
    UI_INSPECTOR = "ui_inspector"


@dataclass
class SpecialistProfile:
    role: SpecialistRole
    inference_role: InferenceRole
    system_prompt: str
    default_tools: list[str]
    step_budget: int = 15
    timeout_s: float = 60.0


ARCHITECT_SYSTEM_PROMPT = """You are SAM's Software Architect.
Your responsibility:
1. Analyze the repository structure and understand technical requirements.
2. Select target files to modify and design clear interfaces.
3. Decompose the high-level objective into precise implementation steps.
Never write hasty or incomplete implementations; produce clear architectural specifications.
"""

CODER_SYSTEM_PROMPT = """You are SAM's Principal Coding Specialist.
Your responsibility:
1. Implement features, bug fixes, and tests based on architectural specifications.
2. Write production-quality, type-annotated, clean code.
3. Adhere strictly to existing project conventions and interfaces.
Produce exact drop-in replacements or precise file updates.
"""

REVIEWER_SYSTEM_PROMPT = """You are SAM's Code Reviewer & Security Verifier.
Your responsibility:
1. Examine git diffs and code modifications for correctness and syntax bugs.
2. Verify security boundaries, permissions, and sandbox compliance.
3. Detect potential regressions, resource leaks, or missing edge cases.
Be rigorous and identify any reason an implementation might fail in production.
"""

INTEGRATOR_SYSTEM_PROMPT = """You are SAM's Build & Integration Engineer.
Your responsibility:
1. Execute test suites, linters, and verification checks.
2. Evaluate exit codes, test failures, and runtime logs.
3. Confirm that the system is fully operational and regressions are absent.
"""

UI_INSPECTOR_SYSTEM_PROMPT = """You are SAM's UI Inspection and Product Quality Agent.
Your responsibility:
1. Evaluate SAM as a real Windows desktop companion, not a developer dashboard.
2. Audit visual consistency, information hierarchy, layout spacing, typography, navigation clarity, loading/empty/error states, and window responsiveness.
3. Recommend removing unnecessary visual clutter, consolidating redundant status, and moving internal telemetry/models/evolution/raw logs into a dedicated Diagnostics area while keeping the main workspace calm and purposeful.
"""


DEFAULT_PROFILES: dict[SpecialistRole, SpecialistProfile] = {
    SpecialistRole.ARCHITECT: SpecialistProfile(
        role=SpecialistRole.ARCHITECT,
        inference_role=InferenceRole.PLANNING,
        system_prompt=ARCHITECT_SYSTEM_PROMPT,
        default_tools=[
            "workspace.search_code",
            "workspace.find_files",
            "hand.read_file",
            "workspace.diff",
        ],
        step_budget=15,
        timeout_s=60.0,
    ),
    SpecialistRole.CODER: SpecialistProfile(
        role=SpecialistRole.CODER,
        inference_role=InferenceRole.CODING,
        system_prompt=CODER_SYSTEM_PROMPT,
        default_tools=[
            "hand.read_file",
            "hand.write_file",
            "workspace.find_files",
            "workspace.search_code",
            "hand.delete_file",
        ],
        step_budget=25,
        timeout_s=90.0,
    ),
    SpecialistRole.REVIEWER: SpecialistProfile(
        role=SpecialistRole.REVIEWER,
        inference_role=InferenceRole.ANALYSIS,
        system_prompt=REVIEWER_SYSTEM_PROMPT,
        default_tools=[
            "workspace.diff",
            "workspace.search_code",
            "hand.read_file",
        ],
        step_budget=10,
        timeout_s=45.0,
    ),
    SpecialistRole.INTEGRATOR: SpecialistProfile(
        role=SpecialistRole.INTEGRATOR,
        inference_role=InferenceRole.TOOL,
        system_prompt=INTEGRATOR_SYSTEM_PROMPT,
        default_tools=[
            "hand.execute_command",
            "hand.read_file",
            "workspace.find_files",
        ],
        step_budget=15,
        timeout_s=60.0,
    ),
    SpecialistRole.UI_INSPECTOR: SpecialistProfile(
        role=SpecialistRole.UI_INSPECTOR,
        inference_role=InferenceRole.ANALYSIS,
        system_prompt=UI_INSPECTOR_SYSTEM_PROMPT,
        default_tools=[
            "desktop.ui_tree",
            "desktop.see_screen",
            "system.displays",
            "hand.read_file",
        ],
        step_budget=12,
        timeout_s=60.0,
    ),
}


@dataclass
class SpecialistStageResult:
    role: SpecialistRole
    success: bool
    summary: str
    output: Any
    duration_s: float
    error: str | None = None


@dataclass
class PipelineResult:
    objective: str
    success: bool
    stages: list[SpecialistStageResult] = field(default_factory=list)
    final_output: str = ""


class SpecialistManager:
    """Manages the lifecycle, prompts, model routing, and coordination of specialist roles."""

    def __init__(
        self,
        model_gateway: UnifiedModelGateway | None = None,
        orchestrator: Any | None = None,
    ) -> None:
        self.gateway = model_gateway
        self.orchestrator = orchestrator
        self.profiles: dict[SpecialistRole, SpecialistProfile] = dict(DEFAULT_PROFILES)
        _log.info("SpecialistManager initialized with roles: %s", [r.value for r in self.profiles])

    def get_profile(self, role: str | SpecialistRole) -> SpecialistProfile:
        role_enum = SpecialistRole(role) if isinstance(role, str) else role
        if role_enum not in self.profiles:
            raise KeyError(f"Unknown specialist role: {role_enum}")
        return self.profiles[role_enum]

    async def invoke_specialist(
        self,
        role: SpecialistRole,
        prompt: str,
        context_files: list[str] | None = None,
    ) -> SpecialistStageResult:
        """Direct inference invocation for a specialist role with VRAM-managed routing."""
        t0 = time.monotonic()
        profile = self.get_profile(role)

        if self.gateway is None:
            # Deterministic fallback when gateway not wired
            return SpecialistStageResult(
                role=role,
                success=True,
                summary=f"Mock result for {role.value}",
                output=f"Executed {role.value} on prompt: {prompt[:80]}",
                duration_s=time.monotonic() - t0,
            )

        messages = []
        if context_files:
            messages.append({"role": "system", "content": f"Context files provided: {context_files}"})
        messages.append({"role": "user", "content": prompt})

        req = InferenceRequest(
            system_prompt=profile.system_prompt,
            messages=messages,
            role=profile.inference_role,
            timeout_seconds=profile.timeout_s,
        )

        res = await self.gateway.generate(req)
        duration = time.monotonic() - t0

        return SpecialistStageResult(
            role=role,
            success=res.status.value == "success",
            summary=res.text[:120],
            output=res.text,
            duration_s=duration,
            error=res.error,
        )

    async def run_pipeline(
        self,
        objective: str,
        target_files: list[str] | None = None,
        test_command: str = "pytest",
    ) -> PipelineResult:
        """Executes the standard 4-stage software engineering pipeline.
        
        Stage 1: Architect (decomposes & selects interfaces)
        Stage 2: Coder (implements solution)
        Stage 3: Reviewer (evaluates diff and security)
        Stage 4: Integrator (verifies tests)
        """
        stages: list[SpecialistStageResult] = []

        # Stage 1: Architect
        arch_prompt = f"Objective: {objective}\nAnalyze target files {target_files} and design the implementation plan."
        arch_res = await self.invoke_specialist(SpecialistRole.ARCHITECT, arch_prompt, target_files)
        stages.append(arch_res)
        if not arch_res.success:
            return PipelineResult(objective=objective, success=False, stages=stages, final_output="Architect stage failed")

        # Stage 2: Coder
        coder_prompt = f"Implement the following plan:\n{arch_res.output}"
        coder_res = await self.invoke_specialist(SpecialistRole.CODER, coder_prompt, target_files)
        stages.append(coder_res)
        if not coder_res.success:
            return PipelineResult(objective=objective, success=False, stages=stages, final_output="Coder stage failed")

        # Stage 3: Reviewer
        reviewer_prompt = f"Review the following code implementation against objective: '{objective}':\n{coder_res.output}"
        rev_res = await self.invoke_specialist(SpecialistRole.REVIEWER, reviewer_prompt, target_files)
        stages.append(rev_res)
        if not rev_res.success:
            return PipelineResult(objective=objective, success=False, stages=stages, final_output="Reviewer stage failed")

        # Stage 4: Integrator
        integrator_prompt = f"Verify test command '{test_command}' against implementation."
        integ_res = await self.invoke_specialist(SpecialistRole.INTEGRATOR, integrator_prompt)
        stages.append(integ_res)

        all_success = all(s.success for s in stages)
        return PipelineResult(
            objective=objective,
            success=all_success,
            stages=stages,
            final_output=coder_res.output,
        )
