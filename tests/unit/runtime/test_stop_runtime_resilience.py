"""Regression: one failing subsystem must not abort the rest of stop_runtime().

Audit finding BUG-001: screen_awareness.stop() and background_work.stop() were awaited
without a guard, so an exception there skipped memory close, gateway shutdown,
session save and compose.shutdown() (knowledge-graph / memory persistence).
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from runtime.orchestrator.bootstrap import stop_runtime


class _Boom:
    async def stop(self) -> None:
        raise RuntimeError("stop failed")


def _context(calls: list[str]) -> SimpleNamespace:
    kg = SimpleNamespace(save=lambda: calls.append("kg.save"))
    mem_core = SimpleNamespace(shutdown=lambda: calls.append("memory_core.shutdown"))

    class _Gateway:
        async def shutdown(self) -> None:
            calls.append("gateway.shutdown")

    return SimpleNamespace(
        screen_awareness=_Boom(),
        background_work=_Boom(),
        watchdog=None,
        event_bridge=None,
        voice_runtime=None,
        server_microphone_backend=None,
        memory_manager=SimpleNamespace(close=lambda: calls.append("memory_manager.close")),
        model_gateway=_Gateway(),
        sessions=SimpleNamespace(save=lambda: calls.append("sessions.save")),
        application=SimpleNamespace(knowledge_graph=kg, memory_core=mem_core, adapters={}),
        running=True,
    )


@pytest.mark.asyncio
async def test_failing_screen_awareness_and_background_work_do_not_abort_shutdown() -> None:
    calls: list[str] = []
    ctx = _context(calls)

    await stop_runtime(ctx)  # must not raise

    assert "memory_manager.close" in calls
    assert "gateway.shutdown" in calls
    assert "sessions.save" in calls
    assert "kg.save" in calls
    assert "memory_core.shutdown" in calls
    assert ctx.running is False
