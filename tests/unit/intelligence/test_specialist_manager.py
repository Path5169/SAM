"""Tests for SpecialistManager and role orchestration (Definitive Architecture Phase 6)."""
from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, MagicMock

from intelligence.gateway.schemas import (
    InferenceRequest,
    InferenceResult,
    InferenceRole,
    InferenceStatus,
)
from intelligence.specialists import (
    PipelineResult,
    SpecialistManager,
    SpecialistRole,
)
from agent_system.orchestrator import AgentOrchestrator
from agent_system.registry import ToolRegistry, ToolSpec


class TestSpecialistManager:
    def test_default_profiles_exist(self):
        mgr = SpecialistManager()
        for role in (SpecialistRole.ARCHITECT, SpecialistRole.CODER, SpecialistRole.REVIEWER, SpecialistRole.INTEGRATOR):
            profile = mgr.get_profile(role)
            assert profile.role == role
            assert len(profile.default_tools) > 0
            assert profile.system_prompt != ""

        # Check model inference roles
        assert mgr.get_profile(SpecialistRole.CODER).inference_role == InferenceRole.CODING
        assert mgr.get_profile(SpecialistRole.ARCHITECT).inference_role == InferenceRole.PLANNING
        assert mgr.get_profile(SpecialistRole.REVIEWER).inference_role == InferenceRole.ANALYSIS
        assert mgr.get_profile(SpecialistRole.INTEGRATOR).inference_role == InferenceRole.TOOL

    @pytest.mark.asyncio
    async def test_invoke_specialist_with_gateway(self):
        mock_gateway = MagicMock()
        mock_gateway.generate = AsyncMock(
            return_value=InferenceResult(
                text="def solve(): return 42",
                model_id="deepseek-coder-v2:latest",
                status=InferenceStatus.SUCCESS,
            )
        )

        mgr = SpecialistManager(model_gateway=mock_gateway)
        res = await mgr.invoke_specialist(SpecialistRole.CODER, "Implement solver")

        assert res.success is True
        assert "def solve():" in res.output
        assert res.role == SpecialistRole.CODER

        # Verify gateway was called with InferenceRole.CODING
        call_req: InferenceRequest = mock_gateway.generate.call_args[0][0]
        assert call_req.role == InferenceRole.CODING

    @pytest.mark.asyncio
    async def test_run_pipeline_success(self):
        mock_gateway = MagicMock()
        mock_gateway.generate = AsyncMock(
            side_effect=[
                # Stage 1: Architect
                InferenceResult(text="Plan: Edit logic.py", status=InferenceStatus.SUCCESS),
                # Stage 2: Coder
                InferenceResult(text="code: logic.py implemented", status=InferenceStatus.SUCCESS),
                # Stage 3: Reviewer
                InferenceResult(text="review: diff is clean, no security risks", status=InferenceStatus.SUCCESS),
                # Stage 4: Integrator
                InferenceResult(text="tests: all 5 tests passed", status=InferenceStatus.SUCCESS),
            ]
        )

        mgr = SpecialistManager(model_gateway=mock_gateway)
        pipeline_res: PipelineResult = await mgr.run_pipeline(
            objective="Add solver function",
            target_files=["logic.py"],
        )

        assert pipeline_res.success is True
        assert len(pipeline_res.stages) == 4
        assert pipeline_res.stages[0].role == SpecialistRole.ARCHITECT
        assert pipeline_res.stages[1].role == SpecialistRole.CODER
        assert pipeline_res.stages[2].role == SpecialistRole.REVIEWER
        assert pipeline_res.stages[3].role == SpecialistRole.INTEGRATOR

    @pytest.mark.asyncio
    async def test_run_pipeline_failure_halts_early(self):
        mock_gateway = MagicMock()
        mock_gateway.generate = AsyncMock(
            side_effect=[
                # Stage 1: Architect fails
                InferenceResult(text="", status=InferenceStatus.ERROR, error="Timeout"),
            ]
        )

        mgr = SpecialistManager(model_gateway=mock_gateway)
        pipeline_res: PipelineResult = await mgr.run_pipeline("Impossible task")

        assert pipeline_res.success is False
        assert len(pipeline_res.stages) == 1
        assert pipeline_res.stages[0].role == SpecialistRole.ARCHITECT

    def test_orchestrator_suggests_specialist_tools(self):
        registry = ToolRegistry()

        async def _dummy(**kwargs):
            return "ok"

        tools = [
            ToolSpec(name="workspace.search_code", description="search code in repo", parameters={"type": "object"}, fn=_dummy),
            ToolSpec(name="workspace.diff", description="show git diff of repo", parameters={"type": "object"}, fn=_dummy),
            ToolSpec(name="hand.read_file", description="read file from disk", parameters={"type": "object"}, fn=_dummy),
            ToolSpec(name="hand.write_file", description="write file to disk", parameters={"type": "object"}, fn=_dummy),
            ToolSpec(name="hand.execute_command", description="execute shell command", parameters={"type": "object"}, fn=_dummy),
        ]
        for t in tools:
            registry.register(t)

        orchestrator = AgentOrchestrator(registry=registry, subagent_factory=lambda s, r: None)

        arch_tools = orchestrator.suggest_tools("architect")
        assert "workspace.search_code" in arch_tools
        assert "workspace.diff" in arch_tools

        coder_tools = orchestrator.suggest_tools("coder")
        assert "hand.write_file" in coder_tools
        assert "hand.read_file" in coder_tools

        reviewer_tools = orchestrator.suggest_tools("reviewer")
        assert "workspace.diff" in reviewer_tools

        integrator_tools = orchestrator.suggest_tools("integrator")
        assert "hand.execute_command" in integrator_tools
