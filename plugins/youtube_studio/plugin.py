"""SAM YouTube Studio plugin.

The plugin owns the orchestration boundary for YouTube-specific capabilities while
reusing SAM's shared rights gate, tool registry, model system, configuration, and
logging. Backends are deliberately replaceable: trend research, local media rendering,
thumbnail generation, metadata, analytics, and official YouTube publishing each live
behind a small adapter.

Refactored onto plugin_system.easy: each capability is a plain typed async function
decorated with `@capability.capability(...)`; its JSON-Schema tool parameters are
inferred from the type hints instead of being hand-written and kept in sync by hand
alongside the function. Capability names, behavior, and the final PLUGIN contract
are unchanged from the original hand-built PluginDescriptor -- see plugin.py.bak in
this directory for the version this replaced.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from content_rights import ContentRightsDenied, PublishRightsRequest, RightsDecisionStatus, SourceMaterial, default_gate
from plugin_system.descriptor import PluginContext, PluginHealth, PluginHealthStatus, PluginPermissions
from plugin_system.easy import CapabilityRegistry, easy_descriptor
from .backends.metadata import MetadataGenerator
from .backends.pipeline import ContentPipeline
from .backends.thumbnail import ThumbnailBackend
from .backends.trend_store import TrendStore
from .backends.trends import TrendEngine
from .backends.video import FFmpegVideoBackend
from .jobs import YouTubeJobStore

capability = CapabilityRegistry("youtube")


class YouTubeCapabilityNotImplemented(RuntimeError):
    """Raised when an optional external backend is unavailable or fails."""


def _output_root() -> Path:
    from config.app_paths import data_root
    root = data_root() / "youtube_studio"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _jsonable_trends(items):
    return [{"title": i.title, "traffic": i.traffic, "url": i.url, "score": i.score, "source": i.source} for i in items]


@capability.capability("research_edit_plan", description=(
    "Research an appropriate edit style and identify required local/external "
    "resources without silently acquiring them."
))
async def research_edit_plan(brief: str, assets: Optional[list] = None, asset_root: Optional[str] = None) -> dict:
    brief = brief.strip()
    if not brief:
        raise ValueError("youtube.research_edit_plan requires brief")
    from .backends.edit_research import EditResearcher, plan_to_dict
    plan = EditResearcher().plan(brief, assets=assets, asset_root=asset_root)
    return plan_to_dict(plan)


@capability.capability("research", description="Research trend signals for a topic.")
async def research(topic: str, geo: str = "IN", limit: int = 10) -> dict:
    topic = topic.strip()
    if not topic:
        raise ValueError("youtube.research requires a non-empty topic")
    limit = max(1, min(int(limit), 50))
    try:
        items = TrendEngine(geo=geo).search(topic, limit=limit)
    except Exception as exc:
        raise YouTubeCapabilityNotImplemented(f"youtube.research unavailable: {exc}") from exc
    store = TrendStore()
    for item in items:
        store.record(topic=topic, title=item.title, traffic=item.traffic, score=item.score, url=item.url, source=item.source)
    return {"topic": topic, "geo": geo.upper(), "items": _jsonable_trends(items), "history": store.history(topic, limit=limit), "source": "Google Trends daily RSS"}


@capability.capability("research_by_genre", description=(
    "Compare candidate genres by real recent YouTube view performance (not just "
    "search-trend buzz) and return the best-performing one plus its top videos, "
    "so content can target one specific high-performing genre instead of a "
    "generic trending topic."
))
async def research_by_genre(
    genres: list,
    region: str = "US",
    published_within_days: int = 30,
    sample_size: int = 15,
    api_key: Optional[str] = None,
) -> dict:
    if not genres:
        raise ValueError("youtube.research_by_genre requires at least one genre")
    key = api_key or os.environ.get("SAM_YOUTUBE_API_KEY", "")
    try:
        from .backends.genre_performance import GenrePerformanceEngine
        published_after = None
        if published_within_days:
            from datetime import datetime, timedelta, timezone
            published_after = (
                datetime.now(timezone.utc) - timedelta(days=int(published_within_days))
            ).strftime("%Y-%m-%dT%H:%M:%SZ")
        engine = GenrePerformanceEngine(api_key=key, region=region)
        reports = engine.rank_genres(list(genres), published_after=published_after, sample_size=sample_size)
    except Exception as exc:
        raise YouTubeCapabilityNotImplemented(f"youtube.research_by_genre unavailable: {exc}") from exc
    return {
        "recommended_genre": reports[0].genre if reports else None,
        "genres": [
            {
                "genre": r.genre,
                "category_id": r.category_id,
                "sample_size": r.sample_size,
                "average_views": r.average_views,
                "median_views": r.median_views,
                "top_videos": [
                    {"video_id": v.video_id, "title": v.title, "channel": v.channel_title, "views": v.view_count}
                    for v in r.top_videos[:5]
                ],
            }
            for r in reports
        ],
    }


@capability.capability("create_video", description="Create a durable video job and optionally render explicit local assets.", risk_tier="reversible")
async def create_video(
    brief: str,
    topic: Optional[str] = None,
    images: Optional[list] = None,
    audio: Optional[str] = None,
    tags: Optional[list] = None,
    assets: Optional[dict] = None,
) -> dict:
    brief = brief.strip()
    if not brief:
        raise ValueError("youtube.create_video requires a non-empty brief")
    topic = str(topic if topic is not None else brief[:120]).strip()
    store = YouTubeJobStore()
    job = store.create(topic=topic, brief=brief, assets=assets or {})
    image_paths = [Path(x) for x in (images or [])]
    audio_path = Path(audio) if audio else None
    if not image_paths:
        return {"job_id": job.id, "status": job.status, "message": "Job persisted; provide explicit local images to render with FFmpeg."}
    try:
        store.update_status(job.id, "EDITING")
        result = ContentPipeline(output_root=_output_root() / "jobs").build(
            job_id=job.id, topic=topic, brief=brief, images=image_paths, audio=audio_path, tags=tags
        )
        store.update_assets(job.id, result)
        store.update_status(job.id, "READY", quality_status="pending")
        return {"job_id": job.id, "status": "READY", "result": result}
    except Exception as exc:
        store.update_status(job.id, "FAILED")
        raise YouTubeCapabilityNotImplemented(f"youtube.create_video media backend failed: {exc}") from exc


@capability.capability("generate_thumbnail", description="Generate an original local thumbnail.")
async def generate_thumbnail(video_id: str = "preview", text: Optional[str] = None, output_path: Optional[str] = None) -> dict:
    video_id = video_id.strip() or "preview"
    text = (text if text is not None else video_id).strip()
    output = Path(output_path) if output_path else (_output_root() / "thumbnails" / f"{video_id}.jpg")
    try:
        path = ThumbnailBackend().generate(text=text, output_path=output)
    except Exception as exc:
        raise YouTubeCapabilityNotImplemented(f"youtube.generate_thumbnail unavailable: {exc}") from exc
    if video_id != "preview" and YouTubeJobStore().get(video_id):
        YouTubeJobStore().update_assets(video_id, {"thumbnail_path": str(path)})
    return {"video_id": video_id, "path": str(path)}


@capability.capability("render_video", description="Render a slideshow from explicit local assets using FFmpeg.")
async def render_video(images: list, audio: Optional[str] = None, output_path: Optional[str] = None, seconds_per_image: float = 4) -> dict:
    image_paths = [Path(x) for x in (images or [])]
    if not image_paths:
        raise ValueError("youtube.render_video requires images")
    output = Path(output_path) if output_path else (_output_root() / "renders" / "render.mp4")
    audio_path = Path(audio) if audio else None
    try:
        path = FFmpegVideoBackend().render_slideshow(images=image_paths, output_path=output, audio=audio_path,
                                                     seconds_per_image=float(seconds_per_image))
    except Exception as exc:
        raise YouTubeCapabilityNotImplemented(f"youtube.render_video unavailable: {exc}") from exc
    return {"path": str(path)}


@capability.capability("generate_script", description="Generate a deterministic baseline script structure from a brief.")
async def generate_script(topic: str = "", brief: str = "") -> dict:
    from .backends.script import LocalScriptBackend
    script = LocalScriptBackend().generate(topic=topic.strip(), brief=brief.strip())
    return {"hook": script.hook, "body": script.body, "outro": script.outro, "text": script.text}


@capability.capability("narrate", description="Generate narration audio through SAM's existing local SpeechEngine.")
async def narrate(text: str, output_path: Optional[str] = None, voice: Optional[str] = None) -> dict:
    text = text.strip()
    if not text:
        raise ValueError("youtube.narrate requires text")
    output = Path(output_path) if output_path else (_output_root() / "audio" / "narration.mp3")
    try:
        from .backends.narration import NarrationBackend
        path = await NarrationBackend().synthesize_to_file(text, output, voice=voice)
        return {"path": str(path)}
    except Exception as exc:
        raise YouTubeCapabilityNotImplemented(f"youtube.narrate unavailable: {exc}") from exc


@capability.capability("generate_metadata", description="Generate title, description, tags and category metadata.")
async def generate_metadata(topic: str = "", brief: str = "", tags: Optional[list] = None) -> dict:
    if not topic and not brief:
        raise ValueError("topic or brief is required")
    m = MetadataGenerator().generate(topic=topic.strip(), brief=brief.strip(), tags=tags)
    return {"title": m.title, "description": m.description, "tags": list(m.tags), "category_id": m.category_id}


@capability.capability("get_analytics", description="Read available YouTube video statistics through the official API.")
async def get_analytics(video_id: str, credentials_file: Optional[str] = None, token_file: Optional[str] = None) -> dict:
    video_id = video_id.strip()
    if not video_id:
        raise ValueError("youtube.get_analytics requires video_id")
    try:
        from .backends.analytics import YouTubeAnalytics
        from .backends.publisher import YouTubePublisher
        publisher = YouTubePublisher(credentials_file=credentials_file, token_file=token_file)
        return YouTubeAnalytics(publisher).video(video_id)
    except Exception as exc:
        raise YouTubeCapabilityNotImplemented(f"youtube.get_analytics unavailable: {exc}") from exc


def _build_rights_request(*, video_id: str, visibility: str, ownership_asserted: bool, ownership_statement: str,
                          source_materials: Optional[list], approved_by_human: Optional[str]) -> PublishRightsRequest:
    del video_id, ownership_statement, approved_by_human
    materials = [
        SourceMaterial(
            title=str(m.get("title") or m.get("name") or ""),
            owner=str(m.get("owner") or ""),
            license=str(m.get("license") or ("licensed" if m.get("owned_or_licensed") else "unlicensed")),
            url=str(m.get("url") or ""),
        )
        for m in (source_materials or [])
        if isinstance(m, dict)
    ]
    return PublishRightsRequest(
        visibility=visibility,
        ownership_asserted=bool(ownership_asserted),
        sources=materials,
    )


@capability.capability(
    "publish",
    description="Publish through the official YouTube API after the SAM rights gate.",
    risk_tier="destructive",
)
async def publish(
    video_id: str = "",
    video_path: Optional[str] = None,
    title: Optional[str] = None,
    description: Optional[str] = None,
    tags: Optional[list] = None,
    credentials_file: Optional[str] = None,
    token_file: Optional[str] = None,
    visibility: str = "private",
    ownership_asserted: bool = False,
    ownership_statement: str = "",
    source_materials: Optional[list] = None,
    approved_by_human: Optional[str] = None,
) -> dict:
    request = _build_rights_request(
        video_id=video_id, visibility=visibility, ownership_asserted=ownership_asserted,
        ownership_statement=ownership_statement, source_materials=source_materials,
        approved_by_human=approved_by_human,
    )
    decision = default_gate().evaluate(request)
    if decision.status == RightsDecisionStatus.DENY:
        raise ContentRightsDenied("YouTube publish denied by content rights gate")
    path = Path(video_path or "")
    if not path.is_file():
        raise ValueError("youtube.publish requires an existing video_path")
    try:
        from .backends.publisher import YouTubePublisher
        metadata = MetadataGenerator().generate(topic=str(title or path.stem),
                                                 brief=str(description or ""), tags=tags)
        response = YouTubePublisher(credentials_file=credentials_file, token_file=token_file).upload(
            video_path=path, title=metadata.title, description=metadata.description,
            tags=metadata.tags, visibility=decision.effective_visibility, category_id=metadata.category_id,
        )
        if request.content_id:
            YouTubeJobStore().update_status(request.content_id, "PUBLISHED", publish_status="published")
        return {"status": "published", "visibility": decision.effective_visibility, "response": response}
    except ContentRightsDenied:
        raise
    except Exception as exc:
        raise YouTubeCapabilityNotImplemented(f"youtube.publish backend unavailable or failed: {exc}") from exc


def _health_check(ctx: PluginContext) -> PluginHealth:
    return PluginHealth(
        PluginHealthStatus.HEALTHY,
        detail="YouTube Studio backends are wired; optional API publishing/analytics require Google OAuth dependencies and credentials.",
        capability_notes={
            "youtube.research": "Google Trends daily RSS signal source",
            "youtube.research_by_genre": "official YouTube Data API adapter (search.list + videos.list); requires SAM_YOUTUBE_API_KEY",
            "youtube.create_video": "durable jobs + local FFmpeg pipeline when explicit assets are supplied",
            "youtube.generate_thumbnail": "local Pillow thumbnail backend",
            "youtube.render_video": "local FFmpeg backend",
            "youtube.generate_metadata": "deterministic local metadata backend",
            "youtube.get_analytics": "official YouTube Data API adapter",
            "youtube.publish": "official YouTube Data API adapter with rights gate",
        },
    )


PLUGIN = easy_descriptor(
    id="youtube_studio",
    name="YouTube Studio",
    version="0.2.0",
    description="Modular YouTube research, content production, analytics, and official publishing.",
    capabilities=capability,
    env_prefix="SAM_YOUTUBE",
    optional_keys=("CHANNEL_ID", "API_KEY", "OAUTH_TOKEN"),
    permissions=PluginPermissions(
        network_access=True, filesystem_write=True,
        credentials_required=("SAM_YOUTUBE_API_KEY", "SAM_YOUTUBE_OAUTH_TOKEN"),
        external_side_effects=True,
        notes="Publishing is restricted to the official API and always passes through ContentRightsGate.",
    ),
    requires_components=["model_orchestrator"],
    health_check=_health_check,
)
