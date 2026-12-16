from __future__ import annotations

import pytest

from model_orchestrator.models import ModelDescriptor, ModelLocation, TaskType
from model_orchestrator.registry import ModelRegistry, ModelRegistryError


def _descriptor(model_id="general_llm", task_type=TaskType.GENERAL_LLM, priority=0):
    return ModelDescriptor(
        model_id=model_id,
        provider="ollama",
        task_type=task_type,
        location=ModelLocation.LOCAL,
        estimated_vram_mb=4000,
        priority=priority,
    )


def test_register_and_get():
    reg = ModelRegistry()
    reg.register(_descriptor())
    assert len(reg) == 1
    assert "general_llm" in reg
    got = reg.get("general_llm")
    assert got is not None
    assert got.provider == "ollama"


def test_get_missing_returns_none():
    reg = ModelRegistry()
    assert reg.get("nope") is None


def test_duplicate_registration_raises():
    reg = ModelRegistry()
    reg.register(_descriptor())
    with pytest.raises(ModelRegistryError):
        reg.register(_descriptor())


def test_deregister():
    reg = ModelRegistry()
    reg.register(_descriptor())
    reg.deregister("general_llm")
    assert len(reg) == 0
    # deregistering something absent is a no-op, not an error
    reg.deregister("still_absent")


def test_by_task_type_sorted_by_priority_desc():
    reg = ModelRegistry()
    reg.register(_descriptor("low_prio_llm", TaskType.GENERAL_LLM, priority=1))
    reg.register(_descriptor("high_prio_llm", TaskType.GENERAL_LLM, priority=10))
    reg.register(_descriptor("coder", TaskType.CODING_LLM, priority=5))

    llms = reg.by_task_type(TaskType.GENERAL_LLM)
    assert [d.model_id for d in llms] == ["high_prio_llm", "low_prio_llm"]

    coders = reg.by_task_type(TaskType.CODING_LLM)
    assert [d.model_id for d in coders] == ["coder"]

    assert reg.by_task_type(TaskType.VIDEO_GENERATION) == []


def test_all_returns_every_descriptor():
    reg = ModelRegistry()
    reg.register(_descriptor("a"))
    reg.register(_descriptor("b", TaskType.STT))
    ids = {d.model_id for d in reg.all()}
    assert ids == {"a", "b"}
