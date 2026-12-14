"""Local media adapters (image, TTS, STT HTTP backends) for core.model_orchestrator."""
from __future__ import annotations

import asyncio
import json
from typing import Any

from .base import ModelAdapter
from . import _http_json


class Automatic1111Adapter(ModelAdapter):
    """Adapter for Automatic1111 Stable Diffusion WebUI HTTP API."""

    def __init__(self, model: str, base_url: str = "http://127.0.0.1:7860") -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")

    async def execute(self, request: Any) -> Any:
        payload = request if isinstance(request, dict) else {"prompt": str(request)}
        return await asyncio.to_thread(_http_json, f"{self.base_url}/sdapi/v1/txt2img", payload, None, 120.0)

    async def health_check(self) -> tuple[bool, str]:
        try:
            await asyncio.to_thread(_http_json, f"{self.base_url}/sdapi/v1/sd-models", None, None, 5.0)
            return True, "ok"
        except Exception as exc:
            return False, str(exc)


class ComfyUIAdapter(ModelAdapter):
    """Adapter for ComfyUI HTTP prompt API."""

    def __init__(self, workflow_template: dict[str, Any] | str, base_url: str = "http://127.0.0.1:8188") -> None:
        self.workflow_template = (
            json.loads(workflow_template) if isinstance(workflow_template, str) else workflow_template
        )
        self.base_url = base_url.rstrip("/")

    async def execute(self, request: Any) -> Any:
        prompt = request.get("workflow") if isinstance(request, dict) and "workflow" in request else self.workflow_template
        return await asyncio.to_thread(_http_json, f"{self.base_url}/prompt", {"prompt": prompt}, None, 120.0)

    async def health_check(self) -> tuple[bool, str]:
        try:
            await asyncio.to_thread(_http_json, f"{self.base_url}/system_stats", None, None, 5.0)
            return True, "ok"
        except Exception as exc:
            return False, str(exc)


class PiperTTSAdapter(ModelAdapter):
    """Adapter for Piper HTTP TTS server."""

    def __init__(self, voice: str, base_url: str = "http://127.0.0.1:5000") -> None:
        self.voice = voice
        self.base_url = base_url.rstrip("/")

    async def execute(self, request: Any) -> Any:
        text = request.get("text") if isinstance(request, dict) else str(request)
        return await asyncio.to_thread(_http_json, f"{self.base_url}/", {"text": text, "voice": self.voice}, None, 30.0)

    async def health_check(self) -> tuple[bool, str]:
        try:
            await asyncio.to_thread(_http_json, f"{self.base_url}/", None, None, 5.0)
            return True, "ok"
        except Exception as exc:
            return False, str(exc)


class WhisperSTTAdapter(ModelAdapter):
    """Adapter for Whisper.cpp / HTTP STT server."""

    def __init__(self, model: str, base_url: str = "http://127.0.0.1:8080") -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")

    async def execute(self, request: Any) -> Any:
        payload = request if isinstance(request, dict) else {"audio": request}
        return await asyncio.to_thread(_http_json, f"{self.base_url}/inference", payload, None, 60.0)

    async def health_check(self) -> tuple[bool, str]:
        try:
            await asyncio.to_thread(_http_json, f"{self.base_url}/", None, None, 5.0)
            return True, "ok"
        except Exception as exc:
            return False, str(exc)


__all__ = [
    "Automatic1111Adapter",
    "ComfyUIAdapter",
    "PiperTTSAdapter",
    "WhisperSTTAdapter",
]
