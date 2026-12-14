"""Runtime adapters for core.model_orchestrator."""
from __future__ import annotations

import asyncio
import inspect
import json
import urllib.error
import urllib.request
from typing import Any, Callable

from .base import ModelAdapter


def _normalize_messages(request: Any) -> tuple[str, list[dict[str, Any]]]:
    if isinstance(request, str):
        return "", [{"role": "user", "content": request}]
    if isinstance(request, dict):
        system = str(request.get("system") or "")
        messages = list(request.get("messages") or [])
        if not messages:
            prompt = request.get("prompt") or request.get("objective") or request.get("input") or ""
            if prompt:
                messages = [{"role": "user", "content": str(prompt)}]
        return system, messages
    return "", [{"role": "user", "content": str(request)}]


def _http_json(url: str, payload: dict[str, Any] | None = None, headers: dict[str, str] | None = None, timeout: float = 30.0) -> Any:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=data, headers=req_headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw) if raw.strip() else {}


class OpenAICompatibleAdapter(ModelAdapter):
    """Adapter for OpenAI-compatible HTTP chat completion endpoints."""

    def __init__(self, model: str, base_url: str = "http://127.0.0.1:8000/v1", api_key: str = "none") -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def _headers(self) -> dict[str, str]:
        if self.api_key and self.api_key != "none":
            return {"Authorization": f"Bearer {self.api_key}"}
        return {}

    async def execute(self, request: Any) -> str:
        system, messages = _normalize_messages(request)
        full_messages: list[dict[str, Any]] = []
        if system:
            full_messages.append({"role": "system", "content": system})
        full_messages.extend(messages)
        payload = {"model": self.model, "messages": full_messages, "stream": False}
        data = await asyncio.to_thread(_http_json, f"{self.base_url}/chat/completions", payload, self._headers(), 60.0)
        choices = data.get("choices") or []
        if choices:
            return str((choices[0].get("message") or {}).get("content") or "")
        return str(data)

    async def health_check(self) -> tuple[bool, str]:
        try:
            await asyncio.to_thread(_http_json, f"{self.base_url}/models", None, self._headers(), 5.0)
            return True, "ok"
        except Exception as exc:
            return False, str(exc)


class OllamaAdapter(OpenAICompatibleAdapter):
    """Adapter for local Ollama endpoints."""

    def __init__(self, model: str, base_url: str = "http://localhost:11434/v1") -> None:
        super().__init__(model=model, base_url=base_url, api_key="none")

    def _ollama_root(self) -> str:
        root = self.base_url.rstrip("/")
        if root.endswith("/v1"):
            root = root[:-3]
        return root

    async def unload(self) -> None:
        try:
            await asyncio.to_thread(
                _http_json,
                f"{self._ollama_root()}/api/generate",
                {"model": self.model, "keep_alive": 0},
                None,
                5.0,
            )
        except Exception:
            pass

    async def health_check(self) -> tuple[bool, str]:
        try:
            data = await asyncio.to_thread(_http_json, f"{self._ollama_root()}/api/tags", None, None, 5.0)
            models = {m.get("name") for m in data.get("models", []) if isinstance(m, dict)}
            if models and self.model not in models and f"{self.model}:latest" not in models:
                return True, f"ollama reachable (model {self.model} not listed in /api/tags)"
            return True, "ok"
        except Exception as exc:
            return False, str(exc)


class CallableAdapter(ModelAdapter):
    """Adapter wrapping SAM's async or sync LLMCaller `(system, messages) -> str`."""

    def __init__(self, caller: Callable[..., Any]) -> None:
        self.caller = caller

    async def execute(self, request: Any) -> Any:
        system, messages = _normalize_messages(request)
        if inspect.iscoroutinefunction(self.caller):
            return await self.caller(system, messages)
        result = await asyncio.to_thread(self.caller, system, messages)
        if inspect.isawaitable(result):
            return await result
        return result


class SpeechAdapter(ModelAdapter):
    """Adapter wrapping SAM's LocalSpeechEngine for STT/TTS."""

    def __init__(self, speech_engine: Any, mode: str = "stt") -> None:
        self.speech_engine = speech_engine
        self.mode = mode

    async def execute(self, request: Any) -> Any:
        if self.mode == "stt":
            audio = request.get("audio") if isinstance(request, dict) else request
            fn = getattr(self.speech_engine, "transcribe", None)
            if fn is None:
                raise RuntimeError("speech engine has no transcribe() method")
            if inspect.iscoroutinefunction(fn):
                return await fn(audio)
            return await asyncio.to_thread(fn, audio)
        text = request.get("text") if isinstance(request, dict) else str(request)
        fn = getattr(self.speech_engine, "speak", None) or getattr(self.speech_engine, "synthesize", None)
        if fn is None:
            raise RuntimeError("speech engine has no speak()/synthesize() method")
        if inspect.iscoroutinefunction(fn):
            return await fn(text)
        return await asyncio.to_thread(fn, text)


__all__ = [
    "ModelAdapter",
    "OllamaAdapter",
    "OpenAICompatibleAdapter",
    "CallableAdapter",
    "SpeechAdapter",
]
