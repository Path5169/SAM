"""Regression tests for the voice fast-path (runtime/voice/fast_intent.py + VoiceRuntime._try_fast_intent).

History: the fast-path used to hand a Signal to a ReflexEngine adapter that the live composition never
creates (and whose code is not in the repo), so "pause" / "close spotify" could never take the fast route.
It now executes through the live ToolRegistry. These tests use a real ToolRegistry and the real
desktop tool functions; only the OS keypress itself is faked.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from agent_system.registry import ToolRegistry, ToolSpec, _validate_tool_args
from runtime.voice import fast_intent as fi
from runtime.voice import runtime as voice_runtime
from runtime.voice.runtime import VoiceRuntime


# ---------------------------------------------------------------- matching

@pytest.mark.parametrize("text,signal", [
    ("pause", "voice.intent.media_play_pause"),
    ("Hey Sam, pause", "voice.intent.media_play_pause"),
    ("play", "voice.intent.media_play_pause"),
    ("volume up", "voice.intent.media_volume_up"),
    ("turn the volume down", "voice.intent.media_volume_down"),
    ("mute", "voice.intent.media_mute"),
    ("next song", "voice.intent.media_next"),
    ("previous track", "voice.intent.media_previous"),
])
def test_short_media_commands_match(text, signal):
    match = fi.match_fast_intent(text)
    assert match is not None and match.signal_type == signal


@pytest.mark.parametrize("text", [
    "I need to pause and think about this for a bit",
    "can you skip the intro paragraph of my email please now",
    "please mute the noise in this recording for me",
])
def test_bare_words_inside_long_sentences_go_to_the_brain(text):
    assert fi.match_fast_intent(text) is None


def test_app_intents_and_length_guard():
    opened = fi.match_fast_intent("open notepad")
    assert opened.signal_type == "voice.intent.open_application" and opened.params == {"name": "notepad"}
    closed = fi.match_fast_intent("close google chrome")
    assert closed.signal_type == "voice.intent.close_application" and closed.params == {"name": "google chrome"}
    assert fi.match_fast_intent("open the pull request and summarise it for me") is None
    assert fi.match_fast_intent("open") is None


@pytest.mark.parametrize("text", ["stop the music", "switch to chrome", "focus on firefox"])
def test_intents_without_a_real_tool_are_not_matched(text):
    # No tool can stop media or focus a window, so these must reach the Brain, not be acknowledged.
    assert fi.match_fast_intent(text) is None


def test_mute_confirmation_does_not_claim_a_direction():
    assert fi.match_fast_intent("unmute").confirmation == "Toggled mute."


# ------------------------------------------- resolution against the REAL tools

_PHRASES = [
    ("pause", "desktop.media_control", {"action": "playpause"}),
    ("next track", "desktop.media_control", {"action": "nexttrack"}),
    ("previous track", "desktop.media_control", {"action": "prevtrack"}),
    ("volume up", "desktop.media_control", {"action": "volumeup"}),
    ("volume down", "desktop.media_control", {"action": "volumedown"}),
    ("mute", "desktop.media_control", {"action": "volumemute"}),
    ("open notepad", "desktop.open_app", {"app": "notepad"}),
    ("close notepad", "desktop.close_app", {"app": "notepad"}),
]


@pytest.mark.parametrize("text,tool,kwargs", _PHRASES)
def test_resolution_targets_registered_tools_with_valid_arguments(text, tool, kwargs):
    from agent_system.desktop_tools import register_desktop_tools

    call = fi.resolve_tool_call(fi.match_fast_intent(text))
    assert call == (tool, kwargs)

    registry = ToolRegistry()
    register_desktop_tools(registry)
    spec = registry.get(tool)
    assert spec is not None, f"fast-path targets {tool!r} but the live desktop tools do not register it"
    _validate_tool_args(spec, kwargs)  # raises on schema mismatch


def test_every_media_action_reaches_the_expected_key(monkeypatch):
    """Runs the real desktop.media_control function; only the OS keypress is replaced."""
    from agent_system import desktop_tools
    from agent_system.desktop_tools import register_desktop_tools

    pressed: list[str] = []
    monkeypatch.setattr(desktop_tools, "_get_pyautogui", lambda: SimpleNamespace(press=pressed.append))
    registry = ToolRegistry()
    register_desktop_tools(registry)

    for text, tool, kwargs in _PHRASES:
        if tool != "desktop.media_control":
            continue
        asyncio.run(registry.invoke(tool, **kwargs))
    assert pressed == ["playpause", "nexttrack", "prevtrack", "volumeup", "volumedown", "volumemute"]


# ------------------------------------------------- VoiceRuntime._try_fast_intent

def _voice_runtime(registry):
    runtime = object.__new__(VoiceRuntime)
    components = {"registry": registry} if registry is not None else {}
    runtime._application = SimpleNamespace(agent_system_components=components)
    return runtime


def _registry_with(tool_name, calls, *, exc=None, coro_sleep=None):
    registry = ToolRegistry()
    schema = {"type": "object", "properties": {"app": {"type": "string"}, "action": {"type": "string"}}}

    if coro_sleep is not None:
        async def fn(**kwargs):
            calls.append(kwargs)
            await asyncio.sleep(coro_sleep)
            return "late"
    else:
        def fn(**kwargs):
            calls.append(kwargs)
            if exc is not None:
                raise exc
            return "ok"

    registry.register(ToolSpec(name=tool_name, description="test", parameters=schema, fn=fn))
    return registry


def test_fast_path_executes_through_registry_and_confirms_only_after_success():
    calls: list[dict] = []
    runtime = _voice_runtime(_registry_with("desktop.open_app", calls))
    match = asyncio.run(runtime._try_fast_intent("open notepad"))
    assert match is not None and match.confirmation == "Opening notepad."
    assert calls == [{"app": "notepad"}]


def test_failed_tool_falls_back_to_brain_with_no_confirmation():
    calls: list[dict] = []
    runtime = _voice_runtime(_registry_with("desktop.close_app", calls, exc=RuntimeError("No open window found")))
    assert asyncio.run(runtime._try_fast_intent("close notepad")) is None
    assert calls == [{"app": "notepad"}]  # it was attempted, and the failure was not reported as success


def test_authorizer_denial_falls_back_to_brain_and_runs_nothing():
    calls: list[dict] = []
    registry = _registry_with("desktop.media_control", calls)

    def deny(spec, kwargs):
        raise PermissionError("approval required")

    registry.set_authorizer(deny)
    assert asyncio.run(_voice_runtime(registry)._try_fast_intent("pause")) is None
    assert calls == []


def test_slow_tool_times_out_and_falls_back(monkeypatch):
    monkeypatch.setattr(voice_runtime, "_FAST_INTENT_TIMEOUT_S", 0.05)
    calls: list[dict] = []
    runtime = _voice_runtime(_registry_with("desktop.open_app", calls, coro_sleep=1.0))
    assert asyncio.run(runtime._try_fast_intent("open notepad")) is None


def test_missing_registry_or_unmatched_text_returns_none():
    assert asyncio.run(_voice_runtime(None)._try_fast_intent("pause")) is None
    calls: list[dict] = []
    runtime = _voice_runtime(_registry_with("desktop.open_app", calls))
    assert asyncio.run(runtime._try_fast_intent("what's the weather like today")) is None
    assert calls == []
