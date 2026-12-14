from __future__ import annotations

from pathlib import Path


class NarrationBackend:
    """Adapter over SAM's existing local SpeechEngine contract."""
    async def synthesize_to_file(self, text: str, output_path: Path, *, voice: str | None = None) -> Path:
        from runtime.voice.engines import LocalSpeechEngine
        result = await LocalSpeechEngine().synthesize(text, voice=voice)
        if not result.available or not result.audio_bytes:
            raise RuntimeError(result.detail or "local TTS produced no audio")
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(result.audio_bytes)
        return output_path
