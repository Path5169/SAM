from __future__ import annotations

from pathlib import Path

import pytest

from plugins.youtube_studio.backends.metadata import MetadataGenerator
from plugins.youtube_studio.backends.thumbnail import ThumbnailBackend
from plugins.youtube_studio.backends.trend_store import TrendStore
from plugins.youtube_studio.backends.trends import TrendEngine, TrendItem
from plugins.youtube_studio.backends.video import FFmpegVideoBackend


def test_metadata_generator_is_deterministic():
    a = MetadataGenerator().generate(topic="SAM AI", brief="Original content", tags=["AI"])
    b = MetadataGenerator().generate(topic="SAM AI", brief="Original content", tags=["AI"])
    assert a == b
    assert "SAM" in a.title


def test_thumbnail_backend_creates_jpeg(tmp_path):
    path = ThumbnailBackend().generate(text="SAM TEST", output_path=tmp_path / "thumb.jpg")
    assert path.is_file()
    assert path.stat().st_size > 100


def test_trend_engine_ranks_relevant_items(monkeypatch):
    engine = TrendEngine()
    monkeypatch.setattr(engine, "fetch", lambda: [
        TrendItem("Python AI tools", 1000, "u1", 100),
        TrendItem("Cricket", 5000, "u2", 50),
    ])
    result = engine.search("Python AI", limit=5)
    assert result[0].title == "Python AI tools"
    assert result[0].score == 100


def test_trend_store_persists(tmp_path):
    store = TrendStore(tmp_path / "trends.db")
    store.record(topic="AI", title="AI tools", traffic=100, score=80, url="u", source="test")
    rows = store.history("AI")
    assert rows and rows[0]["title"] == "AI tools"


@pytest.mark.skipif(FFmpegVideoBackend().ffmpeg is None, reason="ffmpeg unavailable")
def test_ffmpeg_backend_renders_explicit_assets(tmp_path):
    from PIL import Image
    images = []
    for i in range(2):
        p = tmp_path / f"{i}.jpg"
        Image.new("RGB", (320, 180), (20 + i * 20, 40, 60)).save(p)
        images.append(p)
    output = FFmpegVideoBackend().render_slideshow(images=images, output_path=tmp_path / "out.mp4", seconds_per_image=0.2, width=320, height=180)
    assert output.is_file()
    assert output.stat().st_size > 1000

@pytest.mark.skipif(FFmpegVideoBackend().ffmpeg is None, reason="ffmpeg unavailable")
@pytest.mark.asyncio
async def test_create_video_runs_local_pipeline(tmp_path, monkeypatch):
    from PIL import Image
    from plugins.youtube_studio import plugin
    from plugins.youtube_studio.jobs import YouTubeJobStore
    db = tmp_path / "jobs.db"
    monkeypatch.setattr(plugin, "YouTubeJobStore", lambda: YouTubeJobStore(db))
    monkeypatch.setattr(plugin, "_output_root", lambda: tmp_path / "out")
    images = []
    for i in range(2):
        p = tmp_path / f"asset{i}.jpg"
        Image.new("RGB", (320, 180), (40 + i * 10, 50, 60)).save(p)
        images.append(str(p))
    result = await plugin.create_video(brief="Original SAM test", topic="SAM", images=images)
    assert result["status"] == "READY"
    job = YouTubeJobStore(db).get(result["job_id"])
    assert job is not None and job.status == "READY"
    assert Path(result["result"]["video_path"]).is_file()
