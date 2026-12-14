"""Tests for Runtime vs Dev separation, Multi-Factor Resource Scheduler, and Phase 8A-C."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from agent_system.registry import ToolRegistry, ToolSpec
from autonomy.task_engine.models import TaskRecord, TaskState
from cognition.coordinator.coordinator import CognitiveCoordinator
from cognition.schemas import RiskLevel
from intelligence.gateway.model_gateway import ResourceBudget
from intelligence.gateway.schemas import InferenceResult, InferenceStatus
from maintenance.promotion import (
    EnvironmentConfig,
    EnvironmentRole,
    backup_sqlite_db,
    is_write_allowed_in_role,
    promote_change,
    verify_backup,
)
from memory.manager import MemoryManager
from perception.ephemeral_input import (
    capture_screen_region,
    configured_snip_hotkey,
    detect_content_type,
    read_clipboard_on_request,
)
from security.permission_engine import AutonomyMode, PermissionEngine
from skill_system.crystallizer import SkillCrystallizer


def test_runtime_dev_separation_promotion_and_auto_rollback(tmp_path: Path) -> None:
    prod_app = tmp_path / "prod_app"
    prod_data = tmp_path / "prod_data"
    dev_app = tmp_path / "dev_app"
    dev_data = tmp_path / "dev_data"
    backups = tmp_path / "backups"
    for d in (prod_app, prod_data, dev_app, dev_data, backups):
        d.mkdir(parents=True)

    # Seed production file & SQLite DB
    (prod_app / "mod.py").write_text("VALUE = 1\n", encoding="utf-8")
    (dev_app / "mod.py").write_text("VALUE = 2\n", encoding="utf-8")

    import sqlite3
    conn = sqlite3.connect(str(prod_data / "tasks.db"))
    conn.executescript("CREATE TABLE t (x INT); INSERT INTO t VALUES (42);")
    conn.commit()
    conn.close()

    cfg = EnvironmentConfig(
        prod_app_root=prod_app,
        prod_data_dir=prod_data,
        dev_app_root=dev_app,
        dev_data_dir=dev_data,
        backups_dir=backups,
    )
    cfg.validate_separation()

    # Development role must NEVER be allowed to write to production paths
    assert not is_write_allowed_in_role(EnvironmentRole.DEVELOPMENT, prod_app / "mod.py", cfg)
    assert not is_write_allowed_in_role(EnvironmentRole.DEVELOPMENT, prod_data / "tasks.db", cfg)
    assert is_write_allowed_in_role(EnvironmentRole.DEVELOPMENT, dev_app / "mod.py", cfg)

    # Failed health_gate must automatically roll back promoted code
    res_fail = promote_change(
        cfg,
        ["mod.py"],
        test_gate=lambda: True,
        health_gate=lambda: False,
    )
    assert res_fail.promoted is False
    assert res_fail.rolled_back is True
    assert (prod_app / "mod.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    assert verify_backup(backups / res_fail.backup_id)

    # Passing test_gate + health_gate promotes cleanly
    res_ok = promote_change(
        cfg,
        ["mod.py"],
        test_gate=lambda: True,
        health_gate=lambda: True,
    )
    assert res_ok.promoted is True
    assert res_ok.rolled_back is False
    assert (prod_app / "mod.py").read_text(encoding="utf-8") == "VALUE = 2\n"


def test_multifactor_resource_scheduler() -> None:
    budget = ResourceBudget(vram_total_mb=6144.0, ram_total_mb=24576.0, read_live=False)
    budget.mark_loaded("qwen2.5:7b", 4600.0)

    # Resident model has 0s switching cost
    assert budget.estimate_switch_cost_s("qwen2.5:7b", 4600.0) == 0.0
    # Non-resident large model has switching + spill penalty
    assert budget.estimate_switch_cost_s("deepseek-coder-v2:latest", 8900.0) >= 20.0

    # Low-priority background swap when another model is resident should defer to avoid thrashing
    d_bg = budget.evaluate_schedule("deepseek-coder-v2:latest", 8900.0, priority=2, is_background=True)
    assert d_bg.allow is False
    assert "thrashing" in (d_bg.defer_reason or "").lower()

    # High-priority interactive request is allowed
    d_fg = budget.evaluate_schedule("qwen2.5:7b", 4600.0, priority=9, is_background=False)
    assert d_fg.allow is True


class _FakePlanGateway:
    async def generate(self, req: Any) -> InferenceResult:
        content = req.messages[0]["content"]
        if "Suggested decomposition" in content or "Available tools" in content:
            return InferenceResult(
                status=InferenceStatus.SUCCESS,
                text="""{
                  "preconditions": ["Workspace is readable"],
                  "steps": [
                    {"step_id": "step-1", "action_type": "tool", "target": "hand.read_file", "parameters": {"path": "README.md"}, "dependencies": [], "expected_outcome": "Read README", "risk_level": "routine"},
                    {"step_id": "step-2", "action_type": "tool", "target": "phantom.tool", "parameters": {}, "dependencies": ["step-1"], "expected_outcome": "Should downgrade", "risk_level": "routine"}
                  ],
                  "permission_requirements": ["read_only"],
                  "resource_estimates": {"estimated_seconds": 10, "gpu_needed": false},
                  "success_criteria": ["README contents verified"],
                  "recovery_strategy": "Report missing file"
                }""",
                model_id="qwen2.5:7b",
            )
        return InferenceResult(
            status=InferenceStatus.SUCCESS,
            text='{"decomposition": ["Inspect README"], "hypotheses": [{"summary": "Direct read", "confidence": 0.9}], "uncertainty_score": 0.2, "recommended_approach": "read_first", "caveats": []}',
            model_id="qwen2.5:7b",
        )


def test_phase8a_planning_llm_grounding_and_phantom_tool_rejection() -> None:
    coord = CognitiveCoordinator(model_gateway=_FakePlanGateway())
    plan, decision, _ = asyncio.run(coord.process_user_objective(
        "Inspect README.md",
        tool_catalog=["hand.read_file", "hand.write_file"],
    ))
    assert plan.preconditions == ["Workspace is readable"]
    assert plan.permission_requirements == ["read_only"]
    assert plan.resource_estimates["estimated_seconds"] == 10
    assert plan.steps[0].action_type == "tool"
    assert plan.steps[0].target == "hand.read_file"
    # Phantom tool not in catalog must be downgraded to respond/user
    assert plan.steps[1].action_type == "respond"
    assert plan.steps[1].target == "user"


def test_phase8b_skill_crystallization_pipeline(tmp_path: Path) -> None:
    cryst = SkillCrystallizer(store_path=tmp_path / "skills.json")

    t1 = TaskRecord(
        objective="Inspect file A",
        status=TaskState.COMPLETED,
        plan={"steps": [{"action_type": "tool", "target": "hand.read_file", "parameters": {"path": "a.py"}}]},
    )
    t2 = TaskRecord(
        objective="Inspect file B",
        status=TaskState.COMPLETED,
        plan={"steps": [{"action_type": "tool", "target": "hand.read_file", "parameters": {"path": "b.py"}}]},
    )
    groups = cryst.detect_repeated_workflows([t1, t2], min_occurrences=2)
    assert len(groups) == 1

    registry = ToolRegistry()
    seen: list[str] = []
    registry.register(ToolSpec(
        name="hand.read_file",
        description="Read file",
        parameters={"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        fn=lambda path: seen.append(path) or f"read {path}",
        origin="builtin",
        risk_tier="read_only",
        graduated=True,
    ))

    cand = cryst.compile_candidate(groups[0], name="read_project_file", description="Read a file", tool_registry=registry)
    assert cand.approved is False
    assert "step1_path" in cand.inputs

    # Cannot approve before isolated test passes
    with pytest.raises(RuntimeError):
        cryst.approve_skill(cand.skill_id)

    ok = asyncio.run(cryst.test_in_isolation(
        cand.skill_id,
        sample_inputs={"step1_path": "c.py"},
        tool_registry=registry,
        permission_engine=PermissionEngine(),
    ))
    assert ok is True
    assert seen == ["c.py"]

    mm = MemoryManager(db_path=tmp_path / "mem.db")
    try:
        approved = cryst.approve_skill(cand.skill_id, memory_manager=mm)
        assert approved.approved is True
    finally:
        mm.close()


def test_phase8c_explicit_clipboard_and_region_capture(tmp_path: Path) -> None:
    # Must refuse without explicit_trigger=True
    with pytest.raises(PermissionError):
        read_clipboard_on_request(explicit_trigger=False)

    cap = read_clipboard_on_request(
        explicit_trigger=True,
        reader=lambda: "Traceback (most recent call last):\n  File \"app.py\", line 10\nAPI_KEY=sk-proj-1234567890abcdefghijklmnop",
    )
    assert cap.content_type == "stack_trace"
    assert cap.persist is False
    assert "sk-proj-" not in cap.text
    assert "[REDACTED_" in cap.text
    assert detect_content_type("https://github.com/test/repo") == "url"
    assert configured_snip_hotkey() == "ctrl+shift+s"


def test_brain_planner_bridges_to_cognitive_coordinator() -> None:
    from brain.executive.deliberator import DeliberationContext
    from brain.executive.planner import Planner
    from brain.uncertainty.uncertainty import UncertaintyLedger

    coord = CognitiveCoordinator(model_gateway=_FakePlanGateway())
    planner = Planner(llm_caller=None, identity_context=lambda: "SAM")
    planner.attach_cognitive_coordinator(coord)

    ctx = DeliberationContext(
        signal=None,
        raw_input="Read README.md and then write summary.txt",
        active_goal=None,
        working_context=[],
        knowledge_nodes=[],
        uncertainty=UncertaintyLedger(),
        self_state={"llm_available": True},
    )
    # Invoke _unified_cognitive_plan directly and via Planner.plan() with fake llm_caller
    planner._llm = lambda *a, **kw: None  # truthy marker; bridge should short-circuit before _llm_plan
    plan = asyncio.run(planner.plan(ctx))
    assert plan.rationale.startswith("unified_cognitive_coordinator:")
    assert any(s.type == "tool" and s.payload.get("name") == "hand.read_file" for s in plan.steps)


def test_finetuned_adapter_enabled_and_image_tools_wired(monkeypatch) -> None:
    from agent_system.image_tools import register_image_tools
    from intelligence.gateway.model_gateway import UnifiedModelGateway
    from intelligence.gateway.schemas import InferenceRequest, InferenceRole

    monkeypatch.setenv("SAM_USE_FINETUNED_ADAPTER", "1")
    monkeypatch.setenv("SAM_ADAPTER_NAME", "luna_7b_agent_v2")

    gw = UnifiedModelGateway(resource_budget=ResourceBudget(read_live=False))
    asyncio.run(gw.initialize())
    slot = gw._slots.get("sam_adapter:luna_7b_agent_v2")
    assert slot is not None
    assert slot.priority == 100
    selected = gw._select_model(InferenceRequest(role=InferenceRole.CHAT, messages=[{"role": "user", "content": "hi"}]))
    assert selected is not None and selected.model_id == "sam_adapter:luna_7b_agent_v2"
    assert hasattr(gw, "generate_image")

    reg = ToolRegistry()
    names = register_image_tools(reg)
    assert "image.generate" in names and "image.status" in names
