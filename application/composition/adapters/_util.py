"""application/composition/adapters/_util.py

Shared helpers for every component adapter and cross-link shim:

* ``safe``                    -- call something, log + return a default on failure.
* ``run_maybe_async``         -- run a sync-or-async callable from sync code.
* ``shutdown_persistent_loop`` -- stop the shared background event loop.

Why a persistent loop?  Several cores (Brain, EventBus, HealthSupervisor,
IOGatewayCore) create ``asyncio`` tasks inside their lifecycle hooks.  The
component registry drives lifecycle from plain synchronous code, so a
throw-away ``asyncio.run()`` would cancel those tasks the moment it returned.
Every async call made through ``run_maybe_async`` is therefore executed on ONE
long-lived loop running in a daemon thread, so background tasks survive.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
import threading
from typing import Any, Callable

_log = logging.getLogger("sam.application.adapters")

_lock = threading.Lock()
_loop: asyncio.AbstractEventLoop | None = None
_thread: threading.Thread | None = None
_pending: set = set()


def safe(fn: Callable[[], Any], default: Any = None, *, _label: str | None = None) -> Any:
    """Call ``fn()``; on any exception log it and return ``default``."""
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 - this helper exists to contain failures
        _log.warning("%s failed (non-fatal): %r", _label or getattr(fn, "__name__", "call"), exc)
        return default


def _ensure_loop() -> asyncio.AbstractEventLoop:
    global _loop, _thread
    with _lock:
        if _loop is not None and _thread is not None and _thread.is_alive() and _loop.is_running():
            return _loop
        ready = threading.Event()

        def _run() -> None:
            global _loop
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            _loop = loop
            ready.set()
            try:
                loop.run_forever()
            finally:
                try:
                    loop.run_until_complete(loop.shutdown_asyncgens())
                except Exception:  # noqa: BLE001
                    pass
                loop.close()

        _thread = threading.Thread(target=_run, name="sam-adapter-loop", daemon=True)
        _thread.start()
        ready.wait(timeout=5.0)
        if _loop is None:
            raise RuntimeError("persistent adapter event loop failed to start")
        return _loop


async def _await(awaitable: Any) -> Any:
    return await awaitable


def _track(task: "asyncio.Task") -> None:
    _pending.add(task)

    def _done(t: "asyncio.Task") -> None:
        _pending.discard(t)
        if not t.cancelled() and t.exception() is not None:
            _log.warning("background task failed: %r", t.exception())

    task.add_done_callback(_done)


def run_maybe_async(fn: Any, timeout: float | None = None) -> Any:
    """Run ``fn`` (a zero-arg callable, or an awaitable) and return its result.

    * plain value               -> returned immediately.
    * awaitable, any thread     -> executed on the persistent loop; the caller
                                   blocks until it completes (or ``timeout``).
    * awaitable, called FROM the persistent loop's own thread (e.g. a heartbeat
      observer publishing an event) -> blocking would deadlock, so it is
      scheduled as a tracked task and ``None`` is returned.
    """
    result = fn if inspect.isawaitable(fn) else (fn() if callable(fn) else fn)
    if not inspect.isawaitable(result):
        return result
    loop = _ensure_loop()
    if threading.current_thread() is _thread:
        _track(loop.create_task(_await(result)))
        return None
    future = asyncio.run_coroutine_threadsafe(_await(result), loop)
    return future.result(timeout)


def shutdown_persistent_loop(timeout: float = 5.0) -> None:
    """Cancel outstanding tasks and stop the shared loop (idempotent)."""
    global _loop, _thread
    with _lock:
        loop, thread = _loop, _thread
        _loop, _thread = None, None
    if loop is None or thread is None:
        return

    async def _cancel_all() -> None:
        current = asyncio.current_task()
        tasks = [t for t in asyncio.all_tasks() if t is not current]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    try:
        if loop.is_running():
            asyncio.run_coroutine_threadsafe(_cancel_all(), loop).result(timeout)
            loop.call_soon_threadsafe(loop.stop)
    except Exception as exc:  # noqa: BLE001
        _log.debug("persistent loop shutdown: %r", exc)
        try:
            loop.call_soon_threadsafe(loop.stop)
        except Exception:  # noqa: BLE001
            pass
    if thread is not threading.current_thread():
        thread.join(timeout)
