from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from dataclasses import dataclass


@dataclass(frozen=True)
class QualityResult:
    passed: bool
    issues: tuple[str, ...]
    duration_s: float | None = None


class QualityGate:
    """Local pre-publish media sanity gate; it never bypasses ContentRightsGate."""
    def check(self, *, video_path: Path, thumbnail_path: Path | None = None, metadata: dict | None = None) -> QualityResult:
        issues: list[str] = []
        if not video_path.is_file() or video_path.stat().st_size == 0:
            issues.append("video file is missing or empty")
        duration = None
        ffprobe = shutil.which("ffprobe")
        if video_path.is_file() and ffprobe:
            proc = subprocess.run([ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "json", str(video_path)], capture_output=True, text=True, timeout=30)
            if proc.returncode == 0:
                try: duration = float(json.loads(proc.stdout)["format"]["duration"])
                except (KeyError, TypeError, ValueError, json.JSONDecodeError): issues.append("could not read video duration")
            else: issues.append("ffprobe could not inspect the video")
        if duration is not None and duration <= 0: issues.append("video duration must be positive")
        if thumbnail_path is not None and (not thumbnail_path.is_file() or thumbnail_path.stat().st_size == 0):
            issues.append("thumbnail is missing or empty")
        if metadata is not None and not str(metadata.get("title", "")).strip(): issues.append("title is empty")
        return QualityResult(not issues, tuple(issues), duration)
