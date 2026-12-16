from __future__ import annotations

import types

import pytest

from model_orchestrator.task_router import TaskClassification
from model_orchestrator.models import TaskType

from runtime.chat.runtime import ChatRuntime
from runtime.core import model_routing
from runtime.events.router import EventRouter
from runtime.session.manager import SessionManager


class _FakeBrain:
    def __init__(self):
        self.calls = []
        self.seen_task_types = []

    async def think(self, text, role="user"):
        self.calls.append(text)
        self.seen_task_types.append(model_routing.get_active_task_type())
        return f"echo:{text}"


class _FakeTaskRouter:
    def __init__(self, task_type):
        self._task_type = task_type

    def classify(self, text):
        return TaskClassification(task_type=self._task_type, reason="fake")


class _FakeGateway:
    def __init__(self, task_type, image_result=None, image_error=None):
        self.router = _FakeTaskRouter(task_type)
        self._image_result = image_result
        self._image_error = image_error
        self.image_calls = []

    async def generate_image(self, prompt, **kwargs):
        self.image_calls.append(prompt)
        if self._image_error is not None:
            raise self._image_error
        return self._image_result


def _make_application(*, brain, gateway):
    adapter = types.SimpleNamespace(instance=brain)
    return types.SimpleNamespace(
        adapters={"brain": adapter},
        bridges={},
        presentation_push_api=None,
        model_gateway=gateway,
        component_registry=None,
    )


def _make_runtime(application):
    sessions = SessionManager()
    session = sessions.create()
    router = EventRouter()
    return ChatRuntime(application, sessions, router), session


@pytest.mark.asyncio
async def test_general_llm_classification_reaches_brain_normally():
    brain = _FakeBrain()
    gateway = _FakeGateway(TaskType.GENERAL_LLM)
    application = _make_application(brain=brain, gateway=gateway)
    runtime, session = _make_runtime(application)

    output = await runtime.handle_text(session.id, "what's the weather like")

    assert brain.calls == ["what's the weather like"]
    assert output.text == "echo:what's the weather like"
    # The contextvar must be reset after the call -- not left dangling.
    assert model_routing.get_active_task_type() is None


@pytest.mark.asyncio
async def test_coding_classification_is_visible_to_the_llm_caller_during_the_call():
    brain = _FakeBrain()
    gateway = _FakeGateway(TaskType.CODING_LLM)
    application = _make_application(brain=brain, gateway=gateway)
    runtime, session = _make_runtime(application)

    await runtime.handle_text(session.id, "please refactor this function")

    # brain.think() ran while the contextvar was set to CODING_LLM --
    # this is exactly what a RoutingLLMCaller inside Brain would read.
    assert brain.seen_task_types == [TaskType.CODING_LLM]
    assert model_routing.get_active_task_type() is None


@pytest.mark.asyncio
async def test_image_generation_short_circuits_before_brain():
    brain = _FakeBrain()
    gateway = _FakeGateway(
        TaskType.IMAGE_GENERATION,
        image_result={"model_id": "sd15", "images": ["base64png"]},
    )
    application = _make_application(brain=brain, gateway=gateway)
    runtime, session = _make_runtime(application)

    output = await runtime.handle_text(session.id, "draw me a cat wearing a hat")

    assert brain.calls == []  # never reached brain.think()
    assert gateway.image_calls == ["draw me a cat wearing a hat"]
    assert output.metadata["generated"] == "image"
    assert output.metadata["images"] == ["base64png"]

    placeholder = session.conversation.messages[-1]
    assert placeholder.attachments == [
        {"type": "image", "mime": "image/png", "data_b64": "base64png"}
    ]


@pytest.mark.asyncio
async def test_image_generation_failure_reported_not_swallowed():
    brain = _FakeBrain()
    gateway = _FakeGateway(TaskType.IMAGE_GENERATION, image_error=RuntimeError("a1111 unreachable"))
    application = _make_application(brain=brain, gateway=gateway)
    runtime, session = _make_runtime(application)

    output = await runtime.handle_text(session.id, "generate an image of a sunset")

    assert brain.calls == []
    assert "a1111 unreachable" in output.text
    placeholder = session.conversation.messages[-1]
    assert placeholder.status.value == "failed"


@pytest.mark.asyncio
async def test_missing_gateway_degrades_to_ordinary_chat():
    brain = _FakeBrain()
    application = _make_application(brain=brain, gateway=None)
    runtime, session = _make_runtime(application)

    output = await runtime.handle_text(session.id, "please refactor this function")

    assert brain.calls == ["please refactor this function"]
    assert brain.seen_task_types == [None]
    assert output.text == "echo:please refactor this function"
