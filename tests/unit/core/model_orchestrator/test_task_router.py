from __future__ import annotations

import pytest

from model_orchestrator.lifecycle_manager import ModelLifecycleManager
from model_orchestrator.models import (
    GPUInfo,
    GPUVendor,
    ModelDescriptor,
    ModelLocation,
    ResourceSnapshot,
    TaskType,
)
from model_orchestrator.registry import ModelRegistry
from model_orchestrator.task_router import TaskClassifier, TaskRouter, TaskRouterError



# TaskClassifier


@pytest.mark.parametrize("text,expected", [
    ("Can you write a python function to sort a list?", TaskType.CODING_LLM),
    ("Please fix this bug in my code", TaskType.CODING_LLM),
    ("Generate an image of a sunset over mountains", TaskType.IMAGE_GENERATION),
    ("Draw me a cat wearing a hat", TaskType.IMAGE_GENERATION),
    ("Create a video showing the product demo", TaskType.VIDEO_GENERATION),
    ("Transcribe this audio recording for me", TaskType.STT),
    ("Please read this out loud", TaskType.TTS),
    ("What's in this image?", TaskType.VISION),
    ("Describe this photo in detail", TaskType.VISION),
    ("Run OCR on this scanned document", TaskType.OCR),
    ("Rerank these search results by relevance", TaskType.RERANKER),
    ("Compute embeddings for this document", TaskType.EMBEDDING),
    ("What's the weather like today?", TaskType.GENERAL_LLM),
    ("Tell me a joke", TaskType.GENERAL_LLM),
])
def test_classify_matches_expected_task_type(text, expected):
    result = TaskClassifier().classify(text)
    assert result.task_type == expected
    assert result.signals


def test_classify_unmatched_falls_back_to_general_llm():
    result = TaskClassifier().classify("asdkfjasldkfj random gibberish 12345")
    assert result.task_type == TaskType.GENERAL_LLM
    assert "no_pattern_matched" in result.signals


def test_classifier_is_reused_not_rebuilt_per_instance():
    # Patterns are compiled once at class level -- constructing many
    # classifiers should not recompile the regex list each time.
    _ = TaskClassifier()
    patterns_obj = TaskClassifier._PATTERNS
    _ = TaskClassifier()
    assert TaskClassifier._PATTERNS is patterns_obj



# TaskRouter -- selection with no resource/lifecycle managers


def _llm_descriptor(model_id="chat_llm", task_type=TaskType.GENERAL_LLM, priority=0,
                     location=ModelLocation.REMOTE, vram=None, ram=None, provider="anthropic"):
    return ModelDescriptor(
        model_id=model_id, provider=provider, task_type=task_type,
        location=location, estimated_vram_mb=vram, estimated_ram_mb=ram,
        priority=priority,
    )


def test_route_by_explicit_task_type_selects_highest_priority():
    reg = ModelRegistry()
    reg.register(_llm_descriptor("low", priority=1))
    reg.register(_llm_descriptor("high", priority=10))
    router = TaskRouter(reg)

    decision = router.route(task_type=TaskType.GENERAL_LLM)
    assert decision.selected_model_id == "high"
    assert not decision.used_fallback


def test_route_by_text_classifies_then_selects():
    reg = ModelRegistry()
    reg.register(_llm_descriptor("coder", task_type=TaskType.CODING_LLM))
    router = TaskRouter(reg)

    decision = router.route(text="please refactor this function")
    assert decision.task_type == TaskType.CODING_LLM
    assert decision.selected_model_id == "coder"
    assert decision.classification is not None
    assert decision.classification.task_type == TaskType.CODING_LLM


def test_route_no_candidates_returns_none_with_reason():
    reg = ModelRegistry()
    router = TaskRouter(reg)

    decision = router.route(task_type=TaskType.GENERAL_LLM)
    assert decision.selected_model_id is None
    assert "no model registered" in decision.reason


def test_route_falls_back_to_general_llm_when_task_specific_pool_empty():
    reg = ModelRegistry()
    reg.register(_llm_descriptor("chat_llm", task_type=TaskType.GENERAL_LLM))
    router = TaskRouter(reg)

    # Nothing registered for CODING_LLM specifically.
    decision = router.route(task_type=TaskType.CODING_LLM)
    assert decision.selected_model_id == "chat_llm"
    assert decision.used_fallback is True


def test_route_general_llm_has_no_further_fallback():
    reg = ModelRegistry()
    router = TaskRouter(reg)

    decision = router.route(task_type=TaskType.GENERAL_LLM)
    assert decision.selected_model_id is None
    assert decision.used_fallback is False


def test_route_requires_text_or_task_type():
    router = TaskRouter(ModelRegistry())
    with pytest.raises(TaskRouterError):
        router.route()



# TaskRouter -- resource-fit filtering


class _FakeResourceManager:
    def __init__(self, snapshot: ResourceSnapshot):
        self._snapshot = snapshot

    def snapshot(self) -> ResourceSnapshot:
        return self._snapshot


def _snapshot(vram_free_mb=None, ram_available_mb=None):
    gpus = []
    if vram_free_mb is not None:
        gpus.append(GPUInfo(vendor=GPUVendor.NVIDIA, name="fake-gpu",
                             vram_total_mb=vram_free_mb + 1000,
                             vram_free_mb=vram_free_mb))
    return ResourceSnapshot(gpus=gpus, ram_available_mb=ram_available_mb)


def test_route_skips_candidate_that_does_not_fit_in_vram():
    reg = ModelRegistry()
    reg.register(_llm_descriptor(
        "big_local", priority=10, location=ModelLocation.LOCAL, vram=8000,
    ))
    reg.register(_llm_descriptor(
        "small_local", priority=1, location=ModelLocation.LOCAL, vram=1000,
    ))
    rm = _FakeResourceManager(_snapshot(vram_free_mb=2000))
    router = TaskRouter(reg, resource_manager=rm)

    decision = router.route(task_type=TaskType.GENERAL_LLM)
    assert decision.selected_model_id == "small_local"
    assert any("does_not_fit" in s for s in decision.signals)


def test_route_remote_candidate_never_filtered_by_vram():
    reg = ModelRegistry()
    reg.register(_llm_descriptor("remote_llm", location=ModelLocation.REMOTE, vram=999999))
    rm = _FakeResourceManager(_snapshot(vram_free_mb=1))
    router = TaskRouter(reg, resource_manager=rm)

    decision = router.route(task_type=TaskType.GENERAL_LLM)
    assert decision.selected_model_id == "remote_llm"


def test_route_missing_resource_data_treated_as_fits():
    # No resource_manager at all -- absence of a signal must never be
    # treated as "assume it doesn't fit."
    reg = ModelRegistry()
    reg.register(_llm_descriptor("local_llm", location=ModelLocation.LOCAL, vram=999999))
    router = TaskRouter(reg)

    decision = router.route(task_type=TaskType.GENERAL_LLM)
    assert decision.selected_model_id == "local_llm"



# TaskRouter -- lifecycle-aware filtering


@pytest.mark.asyncio
async def test_route_skips_model_in_hard_error_state():
    reg = ModelRegistry()
    reg.register(_llm_descriptor("flaky", priority=10))
    reg.register(_llm_descriptor("stable", priority=1))
    lifecycle = ModelLifecycleManager(reg)

    async def bad_caller(system, messages):
        raise RuntimeError("boom")

    async def good_caller(system, messages):
        return "ok"

    lifecycle.register_backend("flaky", bad_caller)
    lifecycle.register_backend("stable", good_caller)

    with pytest.raises(RuntimeError):
        await lifecycle.call("flaky", "sys", [])

    router = TaskRouter(reg, lifecycle_manager=lifecycle)
    decision = router.route(task_type=TaskType.GENERAL_LLM)
    assert decision.selected_model_id == "stable"
    assert any("unavailable" in s for s in decision.signals)


@pytest.mark.asyncio
async def test_route_and_call_invokes_selected_model():
    reg = ModelRegistry()
    reg.register(_llm_descriptor("chat_llm"))
    lifecycle = ModelLifecycleManager(reg)

    async def caller(system, messages):
        return f"echo:{messages}"

    lifecycle.register_backend("chat_llm", caller)
    router = TaskRouter(reg, lifecycle_manager=lifecycle)

    result = await router.route_and_call("sys", [{"role": "user", "content": "hi"}],
                                          task_type=TaskType.GENERAL_LLM)
    assert result.startswith("echo:")


@pytest.mark.asyncio
async def test_route_and_call_without_lifecycle_manager_raises():
    router = TaskRouter(ModelRegistry())
    with pytest.raises(TaskRouterError):
        await router.route_and_call("sys", [], task_type=TaskType.GENERAL_LLM)


@pytest.mark.asyncio
async def test_route_and_call_rejects_non_llm_task_types():
    reg = ModelRegistry()
    reg.register(_llm_descriptor("img_model", task_type=TaskType.IMAGE_GENERATION))
    lifecycle = ModelLifecycleManager(reg)

    async def caller(system, messages):
        return "should never be called"

    lifecycle.register_backend("img_model", caller)
    router = TaskRouter(reg, lifecycle_manager=lifecycle)

    with pytest.raises(TaskRouterError):
        await router.route_and_call("sys", [], task_type=TaskType.IMAGE_GENERATION)



@pytest.mark.asyncio
async def test_route_credits_back_resident_ollama_sibling_vram():
    # Regression test for the swap-accounting bug: two 7B ollama models
    # on a 6GB card. general_llm loads first and goes IDLE (still
    # resident, still holding ~4700MB per nvidia-smi). Without crediting
    # that back, routing to coding_llm would see live free VRAM (~1300MB)
    # and wrongly conclude the 4700MB coder doesn't fit -- even though
    # requesting it is exactly what makes Ollama evict general_llm.
    reg = ModelRegistry()
    reg.register(_llm_descriptor(
        "general_llm", task_type=TaskType.GENERAL_LLM, provider="ollama",
        location=ModelLocation.LOCAL, vram=4700,
    ))
    reg.register(_llm_descriptor(
        "coding_llm", task_type=TaskType.CODING_LLM, provider="ollama",
        location=ModelLocation.LOCAL, vram=4700,
    ))
    lifecycle = ModelLifecycleManager(reg)

    async def caller(system, messages):
        return "ok"

    lifecycle.register_backend("general_llm", caller)
    lifecycle.register_backend("coding_llm", caller)
    # Bring general_llm to IDLE (resident) the same way a real turn would.
    await lifecycle.call("general_llm", "sys", [])
    assert lifecycle.handle("general_llm").state.value == "idle"

    # Live free VRAM is now low, as it genuinely would be with general_llm resident.
    rm = _FakeResourceManager(_snapshot(vram_free_mb=1300))
    router = TaskRouter(reg, resource_manager=rm, lifecycle_manager=lifecycle)

    decision = router.route(task_type=TaskType.CODING_LLM)
    assert decision.selected_model_id == "coding_llm"
    assert not any("does_not_fit" in s for s in decision.signals)


@pytest.mark.asyncio
async def test_route_no_credit_for_non_evicting_backend():
    # Same shape, but the resident model's provider is NOT in
    # AUTO_EVICTING_BACKENDS (e.g. a hypothetical local backend with no
    # known eviction behavior) -- no credit should be given, and the
    # second model correctly looks like it doesn't fit.
    reg = ModelRegistry()
    reg.register(_llm_descriptor(
        "general_llm", task_type=TaskType.GENERAL_LLM, provider="some_other_local_backend",
        location=ModelLocation.LOCAL, vram=4700,
    ))
    reg.register(_llm_descriptor(
        "coding_llm", task_type=TaskType.CODING_LLM, provider="some_other_local_backend",
        location=ModelLocation.LOCAL, vram=4700,
    ))
    lifecycle = ModelLifecycleManager(reg)

    async def caller(system, messages):
        return "ok"

    lifecycle.register_backend("general_llm", caller)
    lifecycle.register_backend("coding_llm", caller)
    await lifecycle.call("general_llm", "sys", [])

    rm = _FakeResourceManager(_snapshot(vram_free_mb=1300))
    router = TaskRouter(reg, resource_manager=rm, lifecycle_manager=lifecycle)

    decision = router.route(task_type=TaskType.CODING_LLM)
    assert decision.selected_model_id is None
    assert any("does_not_fit" in s for s in decision.signals)


# TaskRouter -- event sink


def test_route_emits_task_routed_event():
    reg = ModelRegistry()
    reg.register(_llm_descriptor("chat_llm"))
    events = []
    router = TaskRouter(reg, event_sink=lambda etype, payload: events.append((etype, payload)))

    router.route(task_type=TaskType.GENERAL_LLM)
    assert len(events) == 1
    assert events[0][0] == "TASK_ROUTED"
    assert events[0][1]["selected_model_id"] == "chat_llm"


def test_route_event_sink_exception_is_swallowed():
    reg = ModelRegistry()
    reg.register(_llm_descriptor("chat_llm"))

    def bad_sink(etype, payload):
        raise RuntimeError("sink broken")

    router = TaskRouter(reg, event_sink=bad_sink)
    # Must not raise.
    decision = router.route(task_type=TaskType.GENERAL_LLM)
    assert decision.selected_model_id == "chat_llm"
