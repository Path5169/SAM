from __future__ import annotations

from datetime import datetime, timedelta, timezone
import asyncio

import pytest

from model_orchestrator.lifecycle_manager import (
    LifecycleError,
    ModelLifecycleManager,
    ModelState,
)
from model_orchestrator.models import ModelDescriptor, ModelLocation, TaskType
from model_orchestrator.registry import ModelRegistry


class _Clock:
    """Manually advanceable clock so idle-timeout tests don't need
    real wall-clock sleeps."""

    def __init__(self, start: datetime | None = None):
        self.now = start or datetime(2026, 1, 1, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


def _registry_with(model_id="chat_llm", idle_timeout_s=300.0):
    reg = ModelRegistry()
    reg.register(ModelDescriptor(
        model_id=model_id, provider="ollama", task_type=TaskType.GENERAL_LLM,
        location=ModelLocation.LOCAL, idle_timeout_s=idle_timeout_s,
    ))
    return reg


def _events():
    log = []
    return log, (lambda etype, payload: log.append((etype, payload)))


@pytest.mark.asyncio
async def test_register_backend_requires_prior_registry_entry():
    reg = ModelRegistry()  # nothing registered
    mgr = ModelLifecycleManager(reg)

    async def caller(system, messages):
        return "hi"

    with pytest.raises(LifecycleError):
        mgr.register_backend("chat_llm", caller)


@pytest.mark.asyncio
async def test_call_transitions_available_to_idle_and_returns_result():
    reg = _registry_with()
    events, sink = _events()
    mgr = ModelLifecycleManager(reg, event_sink=sink)

    async def caller(system, messages):
        return "the answer"

    mgr.register_backend("chat_llm", caller)
    assert mgr.handle("chat_llm").state == ModelState.AVAILABLE

    result = await mgr.call("chat_llm", "sys", [{"role": "user", "content": "hi"}])

    assert result == "the answer"
    handle = mgr.handle("chat_llm")
    assert handle.state == ModelState.IDLE
    assert handle.load_count == 1
    assert handle.last_used_at is not None
    assert handle.error is None

    event_types = [e for e, _ in events]
    assert "MODEL_LOAD_STARTED" in event_types
    assert "MODEL_READY" in event_types
    assert "MODEL_IDLE" in event_types


@pytest.mark.asyncio
async def test_second_call_goes_through_busy_not_loading():
    reg = _registry_with()
    events, sink = _events()
    mgr = ModelLifecycleManager(reg, event_sink=sink)

    async def caller(system, messages):
        return "ok"

    mgr.register_backend("chat_llm", caller)
    await mgr.call("chat_llm", "sys", [])
    events.clear()

    await mgr.call("chat_llm", "sys", [])
    event_types = [e for e, _ in events]
    # already warm (IDLE -> not "cold"), so no second LOAD_STARTED
    assert "MODEL_LOAD_STARTED" not in event_types
    assert mgr.handle("chat_llm").load_count == 2


@pytest.mark.asyncio
async def test_call_failure_reverts_to_available_and_records_error():
    reg = _registry_with()
    events, sink = _events()
    mgr = ModelLifecycleManager(reg, event_sink=sink)

    async def caller(system, messages):
        raise ConnectionError("ollama not running")

    mgr.register_backend("chat_llm", caller)

    with pytest.raises(ConnectionError):
        await mgr.call("chat_llm", "sys", [])

    handle = mgr.handle("chat_llm")
    assert handle.state == ModelState.AVAILABLE
    assert "ollama not running" in handle.error
    assert ("MODEL_LOAD_FAILED", {"model_id": "chat_llm", "error": handle.error}) in events


@pytest.mark.asyncio
async def test_wrap_as_llm_caller_matches_existing_contract():
    reg = _registry_with()
    mgr = ModelLifecycleManager(reg)

    async def caller(system, messages):
        return f"system={system!r} n_messages={len(messages)}"

    mgr.register_backend("chat_llm", caller)
    wrapped = mgr.wrap_as_llm_caller("chat_llm")

    result = await wrapped("be helpful", [{"role": "user", "content": "hi"}])
    assert result == "system='be helpful' n_messages=1"


def test_wrap_as_llm_caller_without_hot_swap_source_has_no_hot_swap_methods():
    # The bare-closure form (no hot_swap_source) intentionally has none
    # of these -- this is the exact gap _HotSwapForwardingCaller exists
    # to close when a hot_swap_source IS given (see the test below).
    reg = _registry_with()
    mgr = ModelLifecycleManager(reg)

    async def caller(system, messages):
        return "ok"

    mgr.register_backend("chat_llm", caller)
    wrapped = mgr.wrap_as_llm_caller("chat_llm")
    assert not hasattr(wrapped, "set_active")
    assert not hasattr(wrapped, "describe")


@pytest.mark.asyncio
async def test_wrap_as_llm_caller_with_hot_swap_source_forwards_hot_swap_methods():
    # Regression: this used to be unreachable -- the wrapped caller
    # handed to ModelGateway/Brain had no .set_active()/.describe() at
    # all, so switch_chat_model (runtime/ui_bridge/connection.py) would
    # find a plain function and fail, even though the underlying
    # LLMRouter it was built from supports hot-swapping fine.
    class _FakeLLMRouter:
        def __init__(self):
            self.active = ("stub", {})

        def set_active(self, backend, **kwargs):
            self.active = (backend, kwargs)

        def describe(self):
            return {"backend": self.active[0], **self.active[1]}

        @property
        def current_backend(self):
            return self.active[0]

        @property
        def current_kwargs(self):
            return self.active[1]

    reg = _registry_with()
    mgr = ModelLifecycleManager(reg)
    router = _FakeLLMRouter()

    async def caller(system, messages):
        return f"handled by {router.current_backend}"

    mgr.register_backend("chat_llm", caller)
    wrapped = mgr.wrap_as_llm_caller("chat_llm", hot_swap_source=router)

    # __call__ still goes through lifecycle tracking.
    result = await wrapped("sys", [])
    assert result == "handled by stub"
    assert mgr.handle("chat_llm").state == ModelState.IDLE

    # Hot-swap methods forward to the router, not lost.
    wrapped.set_active("ollama", model="qwen2.5:7b")
    assert wrapped.current_backend == "ollama"
    assert wrapped.current_kwargs == {"model": "qwen2.5:7b"}
    assert wrapped.describe() == {"backend": "ollama", "model": "qwen2.5:7b"}


@pytest.mark.asyncio
async def test_idle_reap_unloads_after_timeout_and_calls_unload_fn():
    reg = _registry_with(idle_timeout_s=60.0)
    clock = _Clock()
    events, sink = _events()
    mgr = ModelLifecycleManager(reg, event_sink=sink, clock=clock)

    unload_calls = []

    async def caller(system, messages):
        return "ok"

    async def unload_fn():
        unload_calls.append(True)

    mgr.register_backend("chat_llm", caller, unload_fn=unload_fn)
    await mgr.call("chat_llm", "sys", [])
    assert mgr.handle("chat_llm").state == ModelState.IDLE

    # not idle long enough yet
    clock.advance(30.0)
    unloaded = await mgr.sweep_idle()
    assert unloaded == []
    assert unload_calls == []
    assert mgr.handle("chat_llm").state == ModelState.IDLE

    # now past the timeout
    clock.advance(31.0)
    unloaded = await mgr.sweep_idle()
    assert unloaded == ["chat_llm"]
    assert unload_calls == [True]
    assert mgr.handle("chat_llm").state == ModelState.AVAILABLE

    event_types = [e for e, _ in events]
    assert "MODEL_UNLOAD_STARTED" in event_types
    assert "MODEL_UNLOADED" in event_types


@pytest.mark.asyncio
async def test_idle_timeout_none_means_never_auto_unload():
    reg = _registry_with(idle_timeout_s=None)
    clock = _Clock()
    mgr = ModelLifecycleManager(reg, clock=clock)

    async def caller(system, messages):
        return "ok"

    mgr.register_backend("chat_llm", caller)
    await mgr.call("chat_llm", "sys", [])

    clock.advance(10_000_000.0)
    unloaded = await mgr.sweep_idle()
    assert unloaded == []
    assert mgr.handle("chat_llm").state == ModelState.IDLE


@pytest.mark.asyncio
async def test_unload_fn_failure_still_returns_to_available():
    reg = _registry_with(idle_timeout_s=1.0)
    clock = _Clock()
    mgr = ModelLifecycleManager(reg, clock=clock)

    async def caller(system, messages):
        return "ok"

    async def bad_unload():
        raise RuntimeError("network blip")

    mgr.register_backend("chat_llm", caller, unload_fn=bad_unload)
    await mgr.call("chat_llm", "sys", [])
    clock.advance(5.0)

    unloaded = await mgr.sweep_idle()
    # unload_fn raised, but the manager doesn't get stuck in UNLOADING
    assert unloaded == ["chat_llm"]
    assert mgr.handle("chat_llm").state == ModelState.AVAILABLE


@pytest.mark.asyncio
async def test_call_on_unregistered_model_raises():
    reg = _registry_with()
    mgr = ModelLifecycleManager(reg)
    with pytest.raises(LifecycleError):
        await mgr.call("never_registered", "sys", [])


@pytest.mark.asyncio
async def test_start_and_stop_idle_reaper():
    reg = _registry_with(idle_timeout_s=0.01)
    mgr = ModelLifecycleManager(reg)

    calls = []

    async def caller(system, messages):
        return "ok"

    async def unload_fn():
        calls.append(True)

    mgr.register_backend("chat_llm", caller, unload_fn=unload_fn)
    await mgr.call("chat_llm", "sys", [])

    await mgr.start_idle_reaper(interval_s=0.05)
    import asyncio
    await asyncio.sleep(0.2)
    await mgr.stop()

    assert calls  # the background loop actually ran a sweep and unloaded it
    assert mgr.handle("chat_llm").state == ModelState.AVAILABLE

class _Snap:
    total_vram_free_mb = 100.0
    ram_available_mb = 1000.0

class _Resources:
    def snapshot(self):
        return _Snap()

@pytest.mark.asyncio
async def test_resource_admission_blocks_model_that_does_not_fit():
    from model_orchestrator import ModelDescriptor, ModelLocation, TaskType
    registry = ModelRegistry()
    registry.register(ModelDescriptor(
        model_id="huge", provider="local", task_type=TaskType.GENERAL_LLM,
        location=ModelLocation.LOCAL, estimated_vram_mb=500.0,
    ))
    lm = ModelLifecycleManager(registry, resource_manager=_Resources())
    called = False
    async def caller(system, messages):
        nonlocal called
        called = True
        return "ok"
    lm.register_backend("huge", caller)
    with pytest.raises(LifecycleError, match="VRAM"):
        await lm.call("huge", "", [])
    assert called is False

@pytest.mark.asyncio
async def test_warm_call_is_not_blocked_by_its_own_resident_vram():
    # Regression: previously _admit() ran its VRAM check on EVERY call,
    # comparing the model's own estimated footprint against live free
    # VRAM -- which, once the model is actually loaded, is low precisely
    # BECAUSE that model is using it. That made every call after the
    # first look like "doesn't fit," forever. Admission should only
    # gate a COLD load; a warm call to an already-resident model needs
    # no new room.
    class _LowFreeSnap:
        total_vram_free_mb = 200.0  # far less than the model's own 4700MB
        ram_available_mb = 8000.0

    class _LowFreeResources:
        def snapshot(self):
            return _LowFreeSnap()

    registry = ModelRegistry()
    registry.register(ModelDescriptor(
        model_id="general_llm", provider="ollama", task_type=TaskType.GENERAL_LLM,
        location=ModelLocation.LOCAL, estimated_vram_mb=4700.0,
    ))
    lm = ModelLifecycleManager(registry, resource_manager=_LowFreeResources())

    async def caller(system, messages):
        return "ok"

    lm.register_backend("general_llm", caller)
    # First call is cold; the fake snapshot already reports low free VRAM
    # (as if some other process/model already used it), which is fine --
    # admission is honest about a genuinely-tight cold load.
    class _RoomySnap:
        total_vram_free_mb = 5000.0
        ram_available_mb = 8000.0

    class _RoomyResources:
        def snapshot(self):
            return _RoomySnap()

    lm._resource_manager = _RoomyResources()
    await lm.call("general_llm", "sys", [])
    assert lm.handle("general_llm").state == ModelState.IDLE

    # Now free VRAM has dropped to 200MB, as it genuinely would once this
    # model is resident. A second, WARM call to the same model must not
    # be blocked by comparing its own footprint against that number.
    lm._resource_manager = _LowFreeResources()
    result = await lm.call("general_llm", "sys", [])
    assert result == "ok"


@pytest.mark.asyncio
async def test_cold_load_credits_back_evictable_ollama_sibling():
    # The paired fix in TaskRouter, but at the admission layer: general_llm
    # (ollama, 4700MB) is IDLE/resident. Live free VRAM is 1300MB. Loading
    # coding_llm (ollama, 4700MB) for the first time must not be blocked --
    # Ollama will evict general_llm to make room, so its VRAM is credited
    # back for this cold-load check.
    registry = ModelRegistry()
    registry.register(ModelDescriptor(
        model_id="general_llm", provider="ollama", task_type=TaskType.GENERAL_LLM,
        location=ModelLocation.LOCAL, estimated_vram_mb=4700.0,
    ))
    registry.register(ModelDescriptor(
        model_id="coding_llm", provider="ollama", task_type=TaskType.CODING_LLM,
        location=ModelLocation.LOCAL, estimated_vram_mb=4700.0,
    ))

    class _RoomySnap:
        total_vram_free_mb = 5000.0
        ram_available_mb = 8000.0

    class _RoomyResources:
        def snapshot(self):
            return _RoomySnap()

    class _TightSnap:
        total_vram_free_mb = 1300.0
        ram_available_mb = 8000.0

    class _TightResources:
        def snapshot(self):
            return _TightSnap()

    async def caller(system, messages):
        return "ok"

    # general_llm cold-loads while VRAM is genuinely free (nothing else
    # resident yet -- no credit needed or given).
    lm = ModelLifecycleManager(registry, resource_manager=_RoomyResources())
    lm.register_backend("general_llm", caller)
    lm.register_backend("coding_llm", caller)
    await lm.call("general_llm", "sys", [])
    assert lm.handle("general_llm").state == ModelState.IDLE

    # Now VRAM is genuinely tight, as it would be with general_llm resident.
    lm._resource_manager = _TightResources()
    result = await lm.call("coding_llm", "sys", [])
    assert result == "ok"
    assert lm.handle("coding_llm").state == ModelState.IDLE


@pytest.mark.asyncio
async def test_same_model_calls_are_serialized():
    from model_orchestrator import ModelDescriptor, ModelLocation, TaskType
    registry = ModelRegistry()
    registry.register(ModelDescriptor(
        model_id="one", provider="local", task_type=TaskType.GENERAL_LLM,
        location=ModelLocation.LOCAL,
    ))
    lm = ModelLifecycleManager(registry)
    active = 0
    max_active = 0
    async def caller(system, messages):
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0.01)
        active -= 1
        return "ok"
    lm.register_backend("one", caller)
    await asyncio.gather(lm.call("one", "", []), lm.call("one", "", []))
    assert max_active == 1
