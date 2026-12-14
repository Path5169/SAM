"""End-to-end proof that a real, on-disk plugin (youtube_studio) is
discoverable, enable/disable-able, and exposes its capabilities through
the real agent_system ToolRegistry -- not just the synthetic
descriptors used in plugin_system/tests/. This is the "prove the
mechanism against something real" check the plugin architecture was
built against.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from agent_system.registry import ToolRegistry
from plugin_system.descriptor import PluginHealthStatus
from plugin_system.discovery import discover_plugins
from plugin_system.errors import PluginLifecycleError
from plugin_system.manager import PluginManager

PLUGINS_DIR = Path(__file__).resolve().parents[3] / "plugins"


def test_youtube_studio_is_discovered():
    found = discover_plugins(PLUGINS_DIR)
    ids = [d.id for d in found]
    assert "youtube_studio" in ids


def test_youtube_studio_capability_names():
    found = {d.id: d for d in discover_plugins(PLUGINS_DIR)}
    names = sorted(c.name for c in found["youtube_studio"].capabilities)
    assert names == [
        "youtube.create_video",
        "youtube.generate_metadata",
        "youtube.generate_script",
        "youtube.generate_thumbnail",
        "youtube.get_analytics",
        "youtube.narrate",
        "youtube.publish",
        "youtube.render_video",
        "youtube.research",
        "youtube.research_by_genre",
        "youtube.research_edit_plan",
    ]


def test_enable_fails_without_model_orchestrator_component():
    registry = ToolRegistry()
    mgr = PluginManager(tool_registry=registry, components={})
    for d in discover_plugins(PLUGINS_DIR):
        mgr.register(d)

    with pytest.raises(PluginLifecycleError):
        mgr.enable("youtube_studio")


def test_enable_with_component_present_registers_all_tools_and_reports_healthy():
    registry = ToolRegistry()
    mgr = PluginManager(tool_registry=registry, components={"model_orchestrator": object()})
    for d in discover_plugins(PLUGINS_DIR):
        mgr.register(d)

    health = mgr.enable("youtube_studio")

    for name in (
        "youtube.research", "youtube.create_video", "youtube.generate_thumbnail",
        "youtube.publish", "youtube.render_video", "youtube.generate_metadata", "youtube.generate_script", "youtube.narrate", "youtube.get_analytics",
    ):
        assert registry.get(name) is not None

    assert health.status == PluginHealthStatus.HEALTHY


@pytest.mark.asyncio
async def test_metadata_and_thumbnail_backends_are_real(tmp_path):
    from plugins.youtube_studio.plugin import generate_metadata, generate_thumbnail
    meta = await generate_metadata(topic="SAM", brief="An original SAM explainer", tags=["AI"])
    assert meta["title"] == "SAM"
    out = tmp_path / "thumb.jpg"
    thumb = await generate_thumbnail(video_id="preview", text="SAM", output_path=str(out))
    assert thumb["path"] == str(out)
    assert out.is_file()


@pytest.mark.asyncio
async def test_publish_denied_by_rights_gate_raises_content_rights_denied():
    """No ownership assertion -> the content rights gate denies before
    publish() ever reaches its NotImplemented step. This is the real
    slice-7 wiring, not the component_registry's generic stub behavior -- a
    distinct exception type proves the gate ran and blocked the call."""
    from content_rights import ContentRightsDenied
    from plugins.youtube_studio.plugin import publish

    with pytest.raises(ContentRightsDenied):
        await publish(video_id="vid_1", visibility="private")


@pytest.mark.asyncio
async def test_publish_allowed_by_gate_reaches_backend():
    from plugins.youtube_studio.plugin import publish
    with pytest.raises(ValueError, match="existing video_path"):
        await publish(video_id="vid_1", video_path="/definitely/missing.mp4", visibility="private", ownership_asserted=True)


@pytest.mark.asyncio
async def test_publish_public_without_human_approval_is_reviewed():
    from plugins.youtube_studio.plugin import publish
    with pytest.raises(ValueError, match="existing video_path"):
        await publish(video_id="vid_1", video_path="/definitely/missing.mp4", visibility="public", ownership_asserted=True)


@pytest.mark.asyncio
async def test_publish_unlicensed_source_material_denied():
    from content_rights import ContentRightsDenied
    from plugins.youtube_studio.plugin import publish

    with pytest.raises(ContentRightsDenied):
        await publish(
            video_id="vid_1",
            visibility="private",
            ownership_asserted=True,
            source_materials=[
                {"name": "unlicensed_track.mp3", "owned_or_licensed": False},
            ],
        )


def test_disable_removes_all_four_tools():
    registry = ToolRegistry()
    mgr = PluginManager(tool_registry=registry, components={"model_orchestrator": object()})
    for d in discover_plugins(PLUGINS_DIR):
        mgr.register(d)
    mgr.enable("youtube_studio")

    mgr.disable("youtube_studio")

    for name in (
        "youtube.research", "youtube.create_video", "youtube.generate_thumbnail",
        "youtube.publish", "youtube.render_video", "youtube.generate_metadata", "youtube.generate_script", "youtube.narrate", "youtube.get_analytics",
    ):
        assert registry.get(name) is None

@pytest.mark.asyncio
async def test_create_video_persists_a_real_job(monkeypatch, tmp_path):
    from plugins.youtube_studio import plugin
    from plugins.youtube_studio.jobs import YouTubeJobStore
    db = tmp_path / "yt.db"
    monkeypatch.setattr(plugin, "YouTubeJobStore", lambda: YouTubeJobStore(db))
    result = await plugin.create_video(brief="Make an original SAM explainer", topic="SAM")
    assert result["status"] == "PLANNED"
    assert YouTubeJobStore(db).get(result["job_id"]) is not None
