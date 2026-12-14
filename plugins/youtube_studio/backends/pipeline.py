from __future__ import annotations

from pathlib import Path

from .metadata import MetadataGenerator
from .script import LocalScriptBackend
from .quality import QualityGate
from .thumbnail import ThumbnailBackend
from .video import FFmpegVideoBackend


class ContentPipeline:
    def __init__(self, *, output_root: Path):
        self.output_root = Path(output_root)
        self.thumbnail = ThumbnailBackend()
        self.video = FFmpegVideoBackend()
        self.metadata = MetadataGenerator()
        self.script = LocalScriptBackend()
        self.quality = QualityGate()

    def build(self, *, job_id: str, topic: str, brief: str, images: list[Path], audio: Path | None = None, tags: list[str] | None = None) -> dict:
        root = self.output_root / job_id
        root.mkdir(parents=True, exist_ok=True)
        metadata = self.metadata.generate(topic=topic, brief=brief, tags=tags)
        script = self.script.generate(topic=topic, brief=brief)
        thumb = self.thumbnail.generate(text=metadata.title, output_path=root / "thumbnail.jpg")
        video = self.video.render_slideshow(images=images, output_path=root / "video.mp4", audio=audio)
        quality = self.quality.check(video_path=video, thumbnail_path=thumb, metadata={"title": metadata.title})
        if not quality.passed:
            raise RuntimeError("quality gate failed: " + "; ".join(quality.issues))
        return {"video_path": str(video), "thumbnail_path": str(thumb), "script": script.text,
                "metadata": {"title": metadata.title, "description": metadata.description,
                              "tags": list(metadata.tags), "category_id": metadata.category_id},
                "quality": {"passed": quality.passed, "issues": list(quality.issues), "duration_s": quality.duration_s}}
