"""Regression tests for BUG-005, 006, 007, 009, 010, 014, 015."""
from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace

import pytest

from agent_system.registry import ToolRegistry, ToolSpec, arguments_hash, invocation_scope
from application.composition import compose
from application.composition.compose import SimpleComponentAdapter, _brain_probe, _memory_probe
from runtime.cli.headless import _report_ws_exit
from security.permission_engine import (
    CapabilityTier,
    PermissionEngine,
    PolicyDecisionOutcome,
)


def test_brain_adapter_reports_unhealthy_without_gateway():
    adapter = SimpleComponentAdapter("brain", object(), probe=lambda: _brain_probe(None, "qwen2.5:7b"))
    adapter.active = True
    report = adapter.health_check()
    assert report.status.value == "unhealthy"
    assert "no model gateway" in report.detail


def test_memory_adapter_reports_unhealthy_when_closed():
    core = SimpleNamespace(_closed=True)
    adapter = SimpleComponentAdapter("memory", core, probe=lambda: _memory_probe(core))
    adapter.active = True
    report = adapter.health_check()
    assert report.status.value == "unhealthy"
    assert "closed" in report.detail


def test_brain_adapter_healthy_with_gateway_and_slots():
    gateway = SimpleNamespace(_initialized=True, _slots={"qwen2.5:7b": object()})
    adapter = SimpleComponentAdapter("brain", object(), probe=lambda: _brain_probe(gateway, "qwen2.5:7b"))
    adapter.active = True
    report = adapter.health_check()
    assert report.status.value == "healthy"


def test_compose_shutdown_skips_gateway_when_stop_runtime_already_stopped_it():
    calls: list[str] = []

    class _Gateway:
        async def shutdown(self) -> None:
            calls.append("gateway.shutdown")

    app = SimpleNamespace(
        knowledge_graph=None,
        memory_core=None,
        model_gateway=_Gateway(),
        _model_gateway_stopped=True,
        model_orchestrator_llm_lifecycle=None,
        adapters={},
    )
    compose.shutdown(app)
    assert calls == []


def test_compose_shutdown_stops_gateway_when_not_stopped_yet():
    calls: list[str] = []

    class _Gateway:
        async def shutdown(self) -> None:
            calls.append("gateway.shutdown")

    app = SimpleNamespace(
        knowledge_graph=None,
        memory_core=None,
        model_gateway=_Gateway(),
        model_orchestrator_llm_lifecycle=None,
        adapters={},
    )
    compose.shutdown(app)
    assert calls == ["gateway.shutdown"]


@pytest.mark.asyncio
async def test_start_runtime_rolls_back_on_startup_failure(monkeypatch):
    import application.composition.compose as compose_mod
    import runtime.orchestrator.bootstrap as bs

    shut_down: list[object] = []

    async def _boom(**kwargs):
        kwargs["_state"]["application"] = SimpleNamespace(adapters={})
        raise RuntimeError("startup failed")

    monkeypatch.setattr(bs, "_start_runtime_impl", _boom)
    monkeypatch.setattr(compose_mod, "shutdown", lambda app: shut_down.append(app))

    with pytest.raises(RuntimeError, match="startup failed"):
        await bs.start_runtime()

    assert len(shut_down) == 1


def test_report_ws_exit_logs_dead_server(caplog):
    async def _run() -> None:
        async def _boom() -> None:
            raise RuntimeError("bind failed")

        task = asyncio.ensure_future(_boom())
        task.add_done_callback(_report_ws_exit)
        await asyncio.sleep(0)
        await asyncio.sleep(0)

    with caplog.at_level(logging.ERROR, logger="sam.cli.headless"):
        asyncio.run(_run())

    assert any("websocket server task died" in r.getMessage() for r in caplog.records)


def test_registry_passes_invocation_scope_to_authorizer():
    seen: dict[str, object] = {}

    def authorizer(spec, kwargs, *, params_hash=None, project_id=None, trust_level=None, task_id=None):
        seen.update(
            params_hash=params_hash,
            project_id=project_id,
            trust_level=trust_level,
            task_id=task_id,
        )

    registry = ToolRegistry()
    registry.register(ToolSpec(name="test.tool", description="test", fn=lambda **_: "ok"))
    registry.set_authorizer(authorizer)

    with invocation_scope(project_id="proj-1", trust_level="observation", task_id="task-1"):
        asyncio.run(registry.invoke("test.tool", x=1))

    assert seen["project_id"] == "proj-1"
    assert seen["trust_level"] == "observation"
    assert seen["task_id"] == "task-1"
    assert seen["params_hash"] == arguments_hash({"x": 1})


def test_authorizer_without_params_hash_still_works():
    calls: list[tuple] = []
    registry = ToolRegistry()
    registry.register(ToolSpec(name="test.tool", description="test", fn=lambda **_: "ok"))
    registry.set_authorizer(lambda spec, kwargs: calls.append((spec.name, kwargs)))

    assert asyncio.run(registry.invoke("test.tool", x=1)) == "ok"
    assert calls == [("test.tool", {"x": 1})]


def test_session_grant_with_hash_only_allows_same_arguments():
    engine = PermissionEngine()
    engine.set_autonomy_mode("review")
    spec = SimpleNamespace(name="some.write_tool", risk_tier="reversible")
    args = {"value": "a"}
    engine.grant_session_approval("some.write_tool", params_hash=arguments_hash(args))

    assert engine.evaluate(spec, args, params_hash=arguments_hash(args)).outcome == PolicyDecisionOutcome.ALLOW

    other = {"value": "b"}
    assert engine.evaluate(spec, other, params_hash=arguments_hash(other)).outcome == PolicyDecisionOutcome.REQUIRE_APPROVAL


def test_dangerous_command_blocked_even_with_path_kwarg():
    engine = PermissionEngine()
    spec = SimpleNamespace(name="shell.run", risk_tier="reversible")
    tier = engine.classify_tool_call(spec, {"path": "notes.txt", "command": "shutdown /s"})
    assert tier == CapabilityTier.RESTRICTED


def test_all_path_arguments_are_checked():
    from pathlib import Path

    engine = PermissionEngine()
    spec = SimpleNamespace(name="hand.copy_file", risk_tier="reversible")
    bad = str(Path.home() / ".ssh" / "id_rsa")
    tier = engine.classify_tool_call(spec, {"src": "notes.txt", "dest": bad})
    assert tier == CapabilityTier.RESTRICTED
