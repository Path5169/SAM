from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Sequence


class VideoRenderError(RuntimeError):
    pass


class FFmpegVideoBackend:
    """Local FFmpeg backend for assembling user-owned/generated assets.

    It intentionally accepts explicit asset paths and never downloads media by itself.
    """

    def __init__(self, ffmpeg: str | None = None):
        self.ffmpeg = ffmpeg or shutil.which("ffmpeg")

    def render_slideshow(self, *, images: Sequence[Path], output_path: Path, audio: Path | None = None,
                         seconds_per_image: float = 4.0, width: int = 1920, height: int = 1080) -> Path:
        if not self.ffmpeg:
            raise VideoRenderError("ffmpeg executable not found")
        paths = [Path(p) for p in images]
        if not paths:
            raise ValueError("at least one image is required")
        if any(not p.is_file() for p in paths):
            raise FileNotFoundError("one or more image assets do not exist")
        output_path = Path(output_path); output_path.parent.mkdir(parents=True, exist_ok=True)
        # concat demuxer uses a local manifest; all assets remain explicit inputs.
        manifest = output_path.with_suffix(".concat.txt")
        with manifest.open("w", encoding="utf-8") as f:
            for p in paths:
                f.write(f"file '{p.resolve().as_posix().replace(chr(39), chr(39)+chr(92)+chr(39)+chr(39))}'\n")
                f.write(f"duration {max(0.1, float(seconds_per_image))}\n")
            f.write(f"file '{paths[-1].resolve().as_posix()}'\n")
        cmd = [self.ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(manifest)]
        if audio:
            cmd += ["-i", str(Path(audio))]
        vf = f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,format=yuv420p"
        cmd += ["-vf", vf, "-r", "30"]
        if audio:
            cmd += ["-shortest", "-c:a", "aac", "-b:a", "192k"]
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(output_path)]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        finally:
            manifest.unlink(missing_ok=True)
        if proc.returncode != 0:
            raise VideoRenderError(proc.stderr[-4000:] or "ffmpeg failed")
        return output_path
