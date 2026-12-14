from __future__ import annotations

import asyncio

import pytest

from runtime.core.model_routing import (
    RoutingLLMCaller,
    get_active_task_type,
    reset_active_task_type,
    set_active_task_type,
)


class _FakeDecision:
    def __init__(self, selected_model_id, reason="ok"):
        self.selected_model_id = selected_model_id
        self.reason = reason


class _FakeTaskRouter:
    def __init__(self, decision=None, raises=None):
        self._decision = decision
        self._raises = raises
        self.calls = []

    def route(self, *, task_type=None, text=None):
        self.calls.append(task_type)
        if self._raises is not None:
            raise self._raises
        return self._decision


async def _default_caller(system, messages):
    return "default"


async def _coder_caller(system, messages):
    return "coder"


def test_contextvar_defaults_to_none():
    assert get_active_task_type() is None


def test_contextvar_set_and_reset_round_trips():
    token = set_active_task_type("coding_llm")
    try:
        assert get_active_task_type() == "coding_llm"
    finally:
        reset_active_task_type(token)
    assert get_active_task_type() is None


@pytest.mark.asyncio
async def test_no_active_task_type_uses_default_caller():
    router = _FakeTaskRouter(decision=_FakeDecision("coder_llm"))
    caller = RoutingLLMCaller(
        task_router=router, default_caller=_default_caller,
        default_task_type="general_llm", callers_by_model_id={"coder_llm": _coder_caller},
    )
    result = await caller("sys", [])
    assert result == "default"
    assert router.calls == []  # never even asked -- no task type was set


@pytest.mark.asyncio
async def test_default_task_type_uses_default_caller_without_routing():
    router = _FakeTaskRouter(decision=_FakeDecision("coder_llm"))
    caller = RoutingLLMCaller(
        task_router=router, default_caller=_default_caller,
        default_task_type="general_llm", callers_by_model_id={"coder_llm": _coder_caller},
    )
    token = set_active_task_type("general_llm")
    try:
        result = await caller("sys", [])
    finally:
        reset_active_task_type(token)
    assert result == "default"
    assert router.calls == []


@pytest.mark.asyncio
async def test_routed_task_type_uses_selected_caller():
    router = _FakeTaskRouter(decision=_FakeDecision("coder_llm"))
    caller = RoutingLLMCaller(
        task_router=router, default_caller=_default_caller,
        default_task_type="general_llm", callers_by_model_id={"coder_llm": _coder_caller},
    )
    token = set_active_task_type("coding_llm")
    try:
        result = await caller("sys", [])
    finally:
        reset_active_task_type(token)
    assert result == "coder"
    assert router.calls == ["coding_llm"]


@pytest.mark.asyncio
async def test_no_candidate_falls_back_to_default():
    router = _FakeTaskRouter(decision=_FakeDecision(None, reason="no model registered"))
    caller = RoutingLLMCaller(
        task_router=router, default_caller=_default_caller,
        default_task_type="general_llm", callers_by_model_id={"coder_llm": _coder_caller},
    )
    token = set_active_task_type("image_generation")
    try:
        result = await caller("sys", [])
    finally:
        reset_active_task_type(token)
    assert result == "default"


@pytest.mark.asyncio
async def test_selected_model_with_no_registered_caller_falls_back():
    # TaskRouter picked a real model_id, but this RoutingLLMCaller was
    # never given a callable for it (e.g. it's not a text-generation
    # backend this caller knows how to invoke).
    router = _FakeTaskRouter(decision=_FakeDecision("vision_llm"))
    caller = RoutingLLMCaller(
        task_router=router, default_caller=_default_caller,
        default_task_type="general_llm", callers_by_model_id={"coder_llm": _coder_caller},
    )
    token = set_active_task_type("vision")
    try:
        result = await caller("sys", [])
    finally:
        reset_active_task_type(token)
    assert result == "default"


@pytest.mark.asyncio
async def test_task_router_exception_falls_back_to_default():
    router = _FakeTaskRouter(raises=RuntimeError("boom"))
    caller = RoutingLLMCaller(
        task_router=router, default_caller=_default_caller,
        default_task_type="general_llm", callers_by_model_id={"coder_llm": _coder_caller},
    )
    token = set_active_task_type("coding_llm")
    try:
        result = await caller("sys", [])
    finally:
        reset_active_task_type(token)
    assert result == "default"


@pytest.mark.asyncio
async def test_selected_caller_exception_propagates_uncaught():
    # A real failure IN the chosen backend must surface, not be
    # silently swallowed into a fallback response.
    async def _broken_caller(system, messages):
        raise RuntimeError("model backend is down")

    router = _FakeTaskRouter(decision=_FakeDecision("coder_llm"))
    caller = RoutingLLMCaller(
        task_router=router, default_caller=_default_caller,
        default_task_type="general_llm", callers_by_model_id={"coder_llm": _broken_caller},
    )
    token = set_active_task_type("coding_llm")
    try:
        with pytest.raises(RuntimeError, match="model backend is down"):
            await caller("sys", [])
    finally:
        reset_active_task_type(token)


@pytest.mark.asyncio
async def test_concurrent_sessions_do_not_leak_task_type():
    # Regression for the exact reason this uses a ContextVar instead of
    # a plain attribute: two "turns" running concurrently on the same
    # RoutingLLMCaller must never see each other's task type.
    router = _FakeTaskRouter(decision=_FakeDecision("coder_llm"))
    caller = RoutingLLMCaller(
        task_router=router, default_caller=_default_caller,
        default_task_type="general_llm", callers_by_model_id={"coder_llm": _coder_caller},
    )

    results = {}

    async def _turn(name, task_type, delay):
        token = set_active_task_type(task_type)
        try:
            await asyncio.sleep(delay)
            results[name] = await caller("sys", [])
        finally:
            reset_active_task_type(token)

    await asyncio.gather(
        _turn("a", "coding_llm", 0.02),
        _turn("b", "general_llm", 0.0),
    )
    assert results["a"] == "coder"
    assert results["b"] == "default"


def test_set_active_delegates_to_default_caller():
    calls = []

    class _HotSwappable:
        def set_active(self, backend, **kwargs):
            calls.append((backend, kwargs))

        def describe(self):
            return {"backend": "ollama"}

        current_backend = "ollama"
        current_kwargs = {"model": "qwen2.5:7b"}

    router = _FakeTaskRouter(decision=_FakeDecision("coder_llm"))
    hot = _HotSwappable()
    caller = RoutingLLMCaller(
        task_router=router, default_caller=hot,
        default_task_type="general_llm", callers_by_model_id={},
    )
    caller.set_active("ollama", model="qwen2.5:3b")
    assert calls == [("ollama", {"model": "qwen2.5:3b"})]
    assert caller.describe() == {"backend": "ollama"}
    assert caller.current_backend == "ollama"
    assert caller.current_kwargs == {"model": "qwen2.5:7b"}


def test_set_active_raises_if_default_caller_not_swappable():
    router = _FakeTaskRouter(decision=_FakeDecision(None))
    caller = RoutingLLMCaller(
        task_router=router, default_caller=_default_caller,
        default_task_type="general_llm", callers_by_model_id={},
    )
    with pytest.raises(AttributeError):
        caller.set_active("ollama", model="x")
