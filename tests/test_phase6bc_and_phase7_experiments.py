"""Phase 6B/6C verification & Phase 7 Real-World Autonomy Experiments."""
from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path
from typing import Any

from agent_system.registry import ToolRegistry, ToolSpec
from agent_system.workspace_policy import WorkspacePolicy
from autonomy.task_engine.engine import TaskEngine
from autonomy.task_engine.models import TaskState
from autonomy.task_engine.sqlite_store import SQLiteTaskStore
from cognition.coordinator.coordinator import CognitiveCoordinator
from intelligence.gateway.model_gateway import ResourceBudget, UnifiedModelGateway
from intelligence.gateway.schemas import InferenceRequest, InferenceRole, InferenceStatus
from memory.manager import MemoryManager
from runtime.voice.silent_context import SilentContextDetector
from security.permission_engine import AutonomyMode, PermissionEngine, ProjectPermissionProfile


def test_silent_context_detector_suppresses_calls_games_and_quiet_hours() -> None:
    det = SilentContextDetector()
    # Active Zoom call
    s1 = det.check(now=datetime(2026, 12, 5, 14, 0), process_names={"python.exe", "zoom.exe"})
    assert s1.silent is True
    assert "active_call_or_meeting" in s1.reasons

    # Active Roblox / game
    s2 = det.check(now=datetime(2026, 12, 5, 14, 0), process_names={"robloxplayerbeta.exe"})
    assert s2.silent is True
    assert "active_gaming_session" in s2.reasons

    # Quiet hours overnight
    det.quiet_hours = "23:00-07:00"
    s3 = det.check(now=datetime(2026, 12, 5, 23, 30), process_names={"python.exe"})
    assert s3.silent is True
    assert any("quiet_hours" in r for r in s3.reasons)

    # Normal daytime work
    s4 = det.check(now=datetime(2026, 12, 5, 11, 0), process_names={"python.exe", "code.exe"})
    assert s4.silent is False


def test_gpu_busy_defers_background_inference(monkeypatch) -> None:
    monkeypatch.setenv("SAM_SIMULATE_VRAM", "1")
    monkeypatch.setenv("SAM_GPU_BUSY", "1")
    gw = UnifiedModelGateway()
    gw._initialized = True
    gw._budget = ResourceBudget(read_live=False)

    req = InferenceRequest(
        messages=[{"role": "user", "content": "Index background docs"}],
        role=InferenceRole.ANALYSIS,
        options={"background": True},
    )
    res = asyncio.run(gw.generate(req))
    assert res.status == InferenceStatus.VRAM_EXCEEDED
    assert "deferring background inference" in (res.error or "").lower()


def test_decision_memory_persists_across_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "mem.db"
    mm1 = MemoryManager(db_path=db_path)
    try:
        did = mm1.record_decision(
            project_id="SAM",
            problem="Planner used hardcoded templates",
            decision="Wire UnifiedModelGateway into ReasoningSubsystem",
            rationale="Preserve deterministic fallback while enabling real LLM reasoning",
            alternatives=["Replace TaskEngine", "Keep keyword templates"],
            assumptions=["Ollama runs qwen2.5:7b locally"],
            outcome="Verified with unit tests",
        )
        assert did
    finally:
        mm1.close()

    mm2 = MemoryManager(db_path=db_path)
    try:
        recalled = mm2.recall_decisions(project_id="SAM")
        assert len(recalled) >= 1
        assert recalled[0]["decision"] == "Wire UnifiedModelGateway into ReasoningSubsystem"
        assert "Replace TaskEngine" in recalled[0]["alternatives"]
    finally:
        mm2.close()


def test_phase7_autonomy_experiment_crash_recovery_and_return_briefing(tmp_path: Path) -> None:
    """Experiment: Create task, simulate mid-execution interruption, recover on boot, and generate Return Briefing."""
    tasks_db = tmp_path / "tasks.db"
    store1 = SQLiteTaskStore(db_path=tasks_db)

    ws = tmp_path / "workspace"
    ws.mkdir()
    target_file = ws / "notes.txt"

    async def _write_file(path: str, content: str) -> str:
        Path(path).write_text(content, encoding="utf-8")
        return f"wrote {path}"

    async def _read_file(path: str) -> str:
        return Path(path).read_text(encoding="utf-8")

    registry = ToolRegistry()
    registry.register(ToolSpec(
        name="hand.write_file",
        description="Write a file",
        parameters={"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]},
        fn=_write_file,
        origin="builtin",
        risk_tier="reversible",
        graduated=True,
    ))
    registry.register(ToolSpec(
        name="hand.read_file",
        description="Read a file",
        parameters={"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        fn=_read_file,
        origin="builtin",
        risk_tier="read_only",
        graduated=True,
    ))

    perm = PermissionEngine(workspace_policy=WorkspacePolicy(allowed_roots=(ws,)), autonomy_mode=AutonomyMode.AUTO)
    perm.register_project_profile(ProjectPermissionProfile(project_id="exp", root_paths=(ws,), autonomy_mode=AutonomyMode.AUTO))

    # Simulate a task interrupted in EXECUTING state before restart
    engine1 = TaskEngine(store=store1, tool_registry=registry, permission_engine=perm)
    interrupted = engine1.create_task(
        objective="Write experiment summary",
        plan={
            "plan_id": "plan-exp-1",
            "steps": [{"step_id": "step-1", "action_type": "tool", "target": "hand.write_file", "parameters": {"path": str(target_file), "content": "verified content"}}],
            "expected_files": [str(target_file)],
        },
    )
    engine1.transition(interrupted, TaskState.EXECUTING, "Simulated crash mid-execution")

    # Reboot: new TaskEngine recovers interrupted task and completes it
    store2 = SQLiteTaskStore(db_path=tasks_db)
    engine2 = TaskEngine(store=store2, coordinator=CognitiveCoordinator(), tool_registry=registry, permission_engine=perm)
    recovered = engine2.recover_on_startup()
    assert interrupted.task_id in recovered

    final_task = asyncio.run(engine2.execute_task(interrupted.task_id))
    assert final_task.status == TaskState.COMPLETED
    assert target_file.read_text(encoding="utf-8") == "verified content"

    briefing = engine2.generate_return_briefing(since_ts=0.0)
    assert briefing["total_tasks"] >= 1
    assert any(t["task_id"] == interrupted.task_id for t in briefing["completed"])
