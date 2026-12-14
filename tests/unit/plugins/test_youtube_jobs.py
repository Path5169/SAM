from pathlib import Path

from plugins.youtube_studio.jobs import YouTubeJobStore


def test_video_job_survives_store_reopen(tmp_path: Path):
    db = tmp_path / "youtube.db"
    store = YouTubeJobStore(db)
    job = store.create(topic="SAM", brief="Explain SAM's architecture")
    assert job.status == "PLANNED"

    reopened = YouTubeJobStore(db)
    loaded = reopened.get(job.id)
    assert loaded is not None
    assert loaded.brief == job.brief

    updated = reopened.update_status(job.id, "SCRIPTING")
    assert updated.status == "SCRIPTING"
