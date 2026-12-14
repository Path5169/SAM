"""runtime.events.router: the Event Router.

Distinct from, and built on top of, the real EventBus
(core/event_bus) -- not a replacement for it. The EventBus
is the application's internal transport between components (Brain, Memory,
Pain, etc.); this router is runtime's own transport between runtime
subsystems (chat, voice, session, ui_bridge, diagnostics) and out to
connected clients. The two are bridged in one direction only, by
runtime.events.bridge_events: real EventBus domain events (on the
"brain"/"memory"/"component_health" channels registered by
communication/events.py) become RuntimeEvents here; runtime never
publishes back onto the real EventBus, since runtime is a
consumer of the application, not an component within it.

Plain async pub/sub, in-process. No new dependency: asyncio only.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict, defaultdict
from typing import Any, Awaitable, Callable

from ..models.events import RuntimeEvent, RuntimeEventKind

logger = logging.getLogger("runtime.events")

_bg_tasks: set[asyncio.Task] = set()


def _track_bg_task(task: asyncio.Task) -> asyncio.Task:
    """Hold a strong reference to a fire-and-forget task so it isn't
    garbage-collected mid-flight (asyncio's event loop only holds a weak
    reference to Tasks), and log if it raised, since nothing else awaits
    a fire-and-forget task's result."""
    _bg_tasks.add(task)

    def _on_done(t: asyncio.Task) -> None:
        _bg_tasks.discard(t)
        if not t.cancelled() and t.exception() is not None:
            logger.error("background task %r failed: %r", t.get_name(), t.exception())

    task.add_done_callback(_on_done)
    return task

EventHandler = Callable[[RuntimeEvent], Awaitable[None] | None]


class EventRouter:
    """Subscribe by kind (subscribe_kind) or to everything
    (subscribe_all) -- ui_bridge uses subscribe_all to fan every event
    out over WebSocket; chat/voice/diagnostics use subscribe_kind for
    targeted reactions. Handlers may be sync or async; publish() awaits
    async handlers and lets sync handlers run inline. One handler
    raising is logged and does not stop delivery to the others -- the
    same "one failure must not crash the whole thing" rule
    brain/bus/cognitive_bus.py's own _dispatch() follows.
    """

    def __init__(self, *, max_pending_bg: int = 512, dedup_limit: int = 2048) -> None:
        self._kind_subs: dict[RuntimeEventKind, list[EventHandler]] = defaultdict(list)
        self._all_subs: list[EventHandler] = []
        self._handler_loops: dict[EventHandler, asyncio.AbstractEventLoop] = {}
        self._history: list[RuntimeEvent] = []
        self._history_limit = 500
        self._seen_ids: OrderedDict[str, float] = OrderedDict()
        self._dedup_limit = dedup_limit
        self._max_pending_bg = max_pending_bg
        self._dead_letters: list[dict[str, Any]] = []
        self._metrics: dict[str, int] = {
            "published": 0,
            "duplicates_dropped": 0,
            "overflow_dropped": 0,
            "handler_failures": 0,
        }
        # UI WebSocket connections are bound to one asyncio loop. Events may
        # arrive from component-owned background loops, so delivery is always
        # marshalled back to this router loop.
        self._loop: asyncio.AbstractEventLoop | None = None

    def _bind_current_loop(self) -> asyncio.AbstractEventLoop | None:
        if self._loop is None or self._loop.is_closed():
            try:
                self._loop = asyncio.get_running_loop()
            except RuntimeError:
                pass
        return self._loop

    def subscribe_kind(self, kind: RuntimeEventKind, handler: EventHandler) -> None:
        loop = self._bind_current_loop()
        self._kind_subs[kind].append(handler)
        if loop is not None:
            self._handler_loops[handler] = loop

    def subscribe_all(self, handler: EventHandler) -> None:
        loop = self._bind_current_loop()
        self._all_subs.append(handler)
        if loop is not None:
            self._handler_loops[handler] = loop

    def unsubscribe_all(self, handler: EventHandler) -> None:
        if handler in self._all_subs:
            self._all_subs.remove(handler)
        for handlers in self._kind_subs.values():
            if handler in handlers:
                handlers.remove(handler)
        if not any(handler in handlers for handlers in self._kind_subs.values()) and handler not in self._all_subs:
            self._handler_loops.pop(handler, None)

    async def publish(self, event: RuntimeEvent) -> None:
        current_loop = asyncio.get_running_loop()
        loop = self._bind_current_loop()
        if loop is not None and loop.is_closed():
            self._loop = current_loop
            loop = current_loop
        if loop is not None and loop is not current_loop:
            future = asyncio.run_coroutine_threadsafe(self._publish_local(event), loop)
            await asyncio.wrap_future(future)
            return
        await self._publish_local(event)

    async def _publish_local(self, event: RuntimeEvent) -> None:
        if event.id in self._seen_ids:
            event.processing_status = "duplicate_dropped"
            self._metrics["duplicates_dropped"] += 1
            return
        self._seen_ids[event.id] = time.time()
        while len(self._seen_ids) > self._dedup_limit:
            self._seen_ids.popitem(last=False)

        self._metrics["published"] += 1
        self._record(event)
        handlers = list(self._all_subs) + list(self._kind_subs.get(event.kind, []))
        had_failure = False
        for handler in handlers:
            try:
                target_loop = self._handler_loops.get(handler)
                current_loop = asyncio.get_running_loop()
                if target_loop is not None and target_loop is not current_loop and target_loop.is_running():
                    future = asyncio.run_coroutine_threadsafe(
                        self._invoke_handler(handler, event), target_loop,
                    )
                    await asyncio.wrap_future(future)
                else:
                    await self._invoke_handler(handler, event)
            except Exception as exc:
                had_failure = True
                self._metrics["handler_failures"] += 1
                self._dead_letters.append({
                    "event_id": event.id,
                    "kind": event.kind.value,
                    "error": str(exc),
                    "timestamp": time.time(),
                })
                if len(self._dead_letters) > 200:
                    self._dead_letters = self._dead_letters[-200:]
                logger.exception("runtime event handler raised for kind=%s id=%s", event.kind.value, event.id)
        event.processing_status = "partial_failure" if had_failure else "processed"

    @staticmethod
    async def _invoke_handler(handler: EventHandler, event: RuntimeEvent) -> None:
        result = handler(event)
        if asyncio.iscoroutine(result):
            await result

    def publish_soon(self, event: RuntimeEvent) -> None:
        """Fire-and-forget from sync code (e.g. a callback the
        underlying application invokes outside an awaited context).
        Schedules on the running loop; if there is none, publishes are
        dropped with a log line rather than raising into caller code
        that may not expect asyncio errors.
        """
        loop = self._bind_current_loop()
        if loop is None or loop.is_closed():
            logger.warning("runtime event router has no usable loop; dropping event kind=%s", event.kind.value)
            return

        def schedule() -> None:
            if len(_bg_tasks) >= self._max_pending_bg:
                self._metrics["overflow_dropped"] += 1
                logger.warning("EventRouter background queue full (%d); dropping event kind=%s", len(_bg_tasks), event.kind.value)
                return
            _track_bg_task(loop.create_task(self._publish_local(event)))

        try:
            current_loop = asyncio.get_running_loop()
        except RuntimeError:
            current_loop = None
        if current_loop is loop:
            schedule()
        else:
            loop.call_soon_threadsafe(schedule)

    def recent(self, limit: int = 50) -> list[RuntimeEvent]:
        return self._history[-limit:]

    def replay(self, *, since_ts: float = 0.0, task_id: str | None = None) -> list[RuntimeEvent]:
        return [
            e for e in self._history
            if e.created_at >= since_ts and (task_id is None or e.task_id == task_id)
        ]

    def get_metrics(self) -> dict[str, Any]:
        return {
            **self._metrics,
            "history_size": len(self._history),
            "dead_letter_count": len(self._dead_letters),
            "pending_bg_tasks": len(_bg_tasks),
        }

    def _record(self, event: RuntimeEvent) -> None:
        self._history.append(event)
        if len(self._history) > self._history_limit:
            self._history = self._history[-self._history_limit:]
