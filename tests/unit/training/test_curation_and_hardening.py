"""Unit tests for the rating-based curation store and runtime hardening."""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cognition.coordinator.tool_loop import run_tool_loop
from training.curation import CurationStore


def test_curation_store_rate_and_repeatable_export(tmp_path: Path) -> None:
    store = CurationStore(
        db_path=tmp_path / "curation.db",
        jsonl_path=tmp_path / "curated.jsonl",
    )
    e1 = store.record_rating(
        user_prompt="Summarize my notes",
        assistant_response="Here is a clean summary of your notes.",
        rating=5,
        task_type="basic",
        model_used="qwen2.5:7b",
        tools_used=["read_file"],
        tags=["helpful"],
        feedback_note="Accurate and concise",
    )
    e2 = store.record_rating(
        user_prompt="Summarize my notes",
        assistant_response="I could not do that.",
        rating=1,
        task_type="basic",
        model_used="qwen2.5:7b",
    )
    e3 = store.record_rating(
        user_prompt="Run multi-step workspace check",
        assistant_response="Checked 3 files and verified tests passed.",
        rating=4,
        task_type="multi_step",
        model_used="qwen2.5:7b",
        tools_used=["list_dir", "run_command"],
    )

    assert e1.curated is True
    assert e2.curated is False
    assert e3.curated is True

    st = store.stats()
    assert st["total"] == 3
    assert st["curated"] == 2
    assert st["by_rating"]["5"] == 1
    assert st["by_rating"]["1"] == 1
    assert st["by_rating"]["4"] == 1

    # First SFT export
    out1 = tmp_path / "sft_round1.jsonl"
    res1 = store.export_sft_jsonl(out1, min_rating=4, include_previously_exported=True)
    assert res1["count"] == 2
    lines1 = [json.loads(line) for line in out1.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines1) == 2
    assert lines1[0]["messages"][0]["role"] == "user"

    # Second SFT export (reusing curated data again and again)
    out2 = tmp_path / "sft_round2.jsonl"
    res2 = store.export_sft_jsonl(out2, min_rating=4, include_previously_exported=True)
    assert res2["count"] == 2
    assert store.get_entry(e1.entry_id).export_count == 2
    assert store.get_entry(e3.entry_id).export_count == 2

    # DPO preference pair export
    dpo_out = tmp_path / "dpo.jsonl"
    dpo_res = store.export_dpo_pairs(dpo_out)
    assert dpo_res["count"] == 1
    pair = json.loads(dpo_out.read_text(encoding="utf-8").strip())
    assert pair["chosen_rating"] == 5
    assert pair["rejected_rating"] == 1


@dataclass
class _FakeResult:
    text: str
    error: str = ""
    model_id: str = "fake-model"


class _FakeToolSpec:
    name = "ping_tool"
    description = "Ping"
    parameters = {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]}


class _FakeToolRegistry:
    def __init__(self) -> None:
        self.calls = 0

    def all(self) -> list[Any]:
        return [_FakeToolSpec()]

    def get(self, name: str) -> Any:
        return _FakeToolSpec() if name == "ping_tool" else None

    async def invoke(self, name: str, **kwargs: Any) -> str:
        self.calls += 1
        return f"pong:{kwargs.get('x')}"


class _FakeGateway:
    def __init__(self) -> None:
        self.step = 0

    async def generate(self, req: Any) -> _FakeResult:
        self.step += 1
        if self.step in (1, 2):
            return _FakeResult(text='{"tool": "ping_tool", "args": {"x": "1"}}')
        return _FakeResult(text="Done: pong:1")


def test_tool_loop_duplicate_call_guard() -> None:
    reg = _FakeToolRegistry()
    gw = _FakeGateway()
    text, invoked = asyncio.run(
        run_tool_loop(
            model_gateway=gw,
            system_prompt="test",
            messages=[{"role": "user", "content": "ping"}],
            tool_registry=reg,
            max_steps=5,
        )
    )
    assert text == "Done: pong:1"
    assert reg.calls == 1
    assert invoked == ["ping_tool"]


def test_desktop_tools_registration_and_app_resolution() -> None:
    from agent_system.desktop_tools import _resolve_app_target, register_desktop_tools
    from agent_system.registry import ToolRegistry

    reg = ToolRegistry()
    count = register_desktop_tools(reg)
    assert count >= 19
    for name in (
        "hand.click",
        "desktop.click",
        "desktop.click_target",
        "desktop.type_text",
        "desktop.press_key",
        "desktop.scroll",
        "desktop.open_app",
        "desktop.open_url",
        "desktop.see_screen",
        "desktop.ui_tree",
        "desktop.ui_click",
        "desktop.ui_type",
        "desktop.focus_window",
        "desktop.chrome_action",
        "desktop.media_control",
        "desktop.clipboard_read",
        "desktop.clipboard_write",
        "desktop.window_manage",
        "desktop.screenshot_save",
    ):
        assert reg.get(name) is not None

    from runtime.awareness.service import _is_sam_window
    assert _is_sam_window("SAM — Personal AI Companion") is True
    assert _is_sam_window("SAM") is True
    assert _is_sam_window("Visual Studio Code") is False

    resolved = _resolve_app_target("notepad")
    assert resolved is not None and "notepad" in resolved.lower()


def test_spoken_reply_strips_emojis() -> None:
    from runtime.voice.speech_summary import spoken_reply

    out = spoken_reply("Hey! 🚀🔥 Let's build something awesome! ✨")
    assert "🚀" not in out
    assert "🔥" not in out
    assert "✨" not in out
    assert "Hey!" in out and "awesome!" in out


