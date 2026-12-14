"""Bridge between SAM's Python runtime/event system and the Rust sam_native extension."""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from .models.events import RuntimeEvent, RuntimeEventKind

logger = logging.getLogger("sam.runtime.native_bridge")

try:
    import sam_native as _sam_native  # type: ignore[import-not-found]
    NATIVE_AVAILABLE = True
except Exception as _imp_exc:
    _sam_native = None
    NATIVE_AVAILABLE = False
    logger.debug("sam_native extension not available (using Python fallbacks): %s", _imp_exc)


def is_native_available() -> bool:
    return NATIVE_AVAILABLE and _sam_native is not None


def new_cancel_token() -> Any | None:
    if not is_native_available():
        return None
    return _sam_native.CancellationToken()


def get_system_health() -> dict[str, Any] | None:
    if not is_native_available():
        return None
    return json.loads(_sam_native.system_health_json())


def list_processes(limit: int = 20, sort_by: str = "ram") -> list[dict[str, Any]] | None:
    if not is_native_available():
        return None
    return json.loads(_sam_native.list_processes_json(limit, sort_by))


def inspect_process(pid: int) -> dict[str, Any] | None:
    if not is_native_available():
        return None
    raw = _sam_native.inspect_process_json(int(pid))
    return json.loads(raw) if raw else None


def terminate_process(pid: int) -> bool:
    if not is_native_available():
        raise RuntimeError("Native Rust runtime (sam_native) is not available.")
    return bool(_sam_native.terminate_process(int(pid)))


def run_command(
    program: str,
    args: list[str] | None = None,
    *,
    cwd: str | None = None,
    timeout_ms: int = 15000,
    cancel_token: Any | None = None,
) -> dict[str, Any]:
    if not is_native_available():
        raise RuntimeError("Native Rust runtime (sam_native) is not available.")
    return json.loads(
        _sam_native.run_command_json(program, list(args or []), cwd, int(timeout_ms), cancel_token)
    )


def get_active_window() -> dict[str, Any] | None:
    if not is_native_available():
        return None
    raw = _sam_native.active_window_json()
    return json.loads(raw) if raw else None


def list_windows(limit: int = 25) -> list[dict[str, Any]] | None:
    if not is_native_available():
        return None
    return json.loads(_sam_native.list_windows_json(int(limit)))


def search_files(
    root: str,
    query: str,
    *,
    max_results: int = 30,
    include_content: bool = False,
    cancel_token: Any | None = None,
) -> list[dict[str, Any]] | None:
    if not is_native_available():
        return None
    return json.loads(
        _sam_native.search_files_json(root, query, int(max_results), bool(include_content), cancel_token)
    )


def read_clipboard_text() -> str | None:
    if not is_native_available():
        return None
    return str(_sam_native.read_clipboard_text())


def write_clipboard_text(text: str) -> None:
    if not is_native_available():
        raise RuntimeError("Native Rust runtime (sam_native) is not available.")
    _sam_native.write_clipboard_text(text)


class NativeRuntimeBridge:
    """Manages the background Rust NativeRuntime and pumps NativeEvents into SAM's EventRouter."""

    def __init__(self, *, event_capacity: int = 512, poll_interval_ms: int = 1000) -> None:
        self._poll_interval_ms = poll_interval_ms
        self._native = _sam_native.NativeRuntime(event_capacity) if is_native_available() else None
        self._pump_task: asyncio.Task | None = None
        self._router: Any = None
        self._event_bus: Any = None

    @property
    def available(self) -> bool:
        return self._native is not None

    def start(self, router: Any, *, event_bus: Any = None, watch_paths: tuple[str, ...] = ()) -> bool:
        if self._native is None:
            return False
        self._router = router
        self._event_bus = event_bus
        self._native.start(self._poll_interval_ms)
        for path in watch_paths:
            try:
                self._native.watch_directory(path)
            except Exception as exc:
                logger.warning("NativeRuntimeBridge failed to watch %r: %s", path, exc)

        if self._pump_task is None or self._pump_task.done():
            self._pump_task = asyncio.create_task(self._pump_loop(), name="sam-native-event-pump")
        logger.info("NativeRuntimeBridge started (poll_interval_ms=%d)", self._poll_interval_ms)
        return True

    def watch_directory(self, path: str) -> None:
        if self._native is None:
            raise RuntimeError("Native Rust runtime (sam_native) is not available.")
        self._native.watch_directory(path)

    def unwatch_directory(self, path: str) -> bool:
        if self._native is None:
            return False
        return bool(self._native.unwatch_directory(path))

    def status(self) -> dict[str, Any]:
        if self._native is None:
            return {"available": False, "running": False}
        data = json.loads(self._native.status_json())
        data["available"] = True
        return data

    async def _pump_loop(self) -> None:
        try:
            while self._native is not None:
                await asyncio.sleep(0.25)
                raw = await asyncio.to_thread(self._native.drain_events_json, 64)
                events = json.loads(raw)
                for ev in events:
                    kind = ev.get("kind", "native.event")
                    source = ev.get("source", "sam_native")
                    try:
                        payload = json.loads(ev.get("payload_json") or "{}")
                    except Exception:
                        payload = {"raw": ev.get("payload_json")}
                    if self._router is not None:
                        self._router.publish_soon(RuntimeEvent(
                            kind=RuntimeEventKind.ACTIVITY,
                            session_id=None,
                            payload={"event": f"native.{kind}", "native_timestamp_ms": ev.get("timestamp_ms"), **payload},
                            source=source,
                        ))
                    if self._event_bus is not None and hasattr(self._event_bus, "publish"):
                        try:
                            self._event_bus.publish("perception", payload, event_type=kind, source=source)
                        except Exception:
                            pass
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("NativeRuntimeBridge pump loop exited unexpectedly", exc_info=True)

    async def stop(self) -> None:
        if self._pump_task is not None and not self._pump_task.done():
            self._pump_task.cancel()
            try:
                await self._pump_task
            except (asyncio.CancelledError, Exception):
                pass
        self._pump_task = None
        if self._native is not None:
            await asyncio.to_thread(self._native.stop)
            logger.info("NativeRuntimeBridge stopped")
