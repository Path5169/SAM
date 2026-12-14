"""runtime.diagnostics.watchdog: a continuous, live failure/health feed
across every component, for the debug console.

Three signal sources feed into the same two outbound channels
(RuntimeEventKind.COMPONENT_HEALTH for per-component status, RUNTIME_STATUS for
full snapshots, WATCHDOG_ALERT for everything else):

  1. Periodic poll (this module): every `poll_interval` seconds, calls
     the *existing* application_health_summary(application) -- the same
     rollup tools/ui/debug_ui.py already reads at connect-time -- and diffs
     it against the previous poll. A status change on ANY of the
     application's components (application.adapters, currently 25) publishes an
     COMPONENT_HEALTH event; every poll also publishes a RUNTIME_STATUS
     "watchdog_snapshot" so a connected client always has a fresh full
     picture, not just a one-shot at connect. This is deliberately a
     thin wrapper around code that already exists -- it does not
     reimplement per-component health logic.

  2. Bus delivery failures (core/event_bus/bus/
     communication_bus.py): when any component's event-handler raises while
     processing a bus event, the Dispatcher already isolates that
     failure (see dispatch.py) -- it just never went anywhere before.
     CommunicationBus now re-publishes it onto the "component_health"
     channel, which runtime.events.bridge_events already bridges to
     this same COMPONENT_HEALTH kind with zero changes needed here.

  3. Process-wide log tap (WatchdogLogHandler, below): attached to the
     root logger, so any WARNING/ERROR logged anywhere in the process
     -- by any component, adapter, or runtime subsystem, via the standard
     `logging` module, which the overwhelming majority of this
     codebase already uses -- surfaces as a WATCHDOG_ALERT immediately.
     This is the net that catches failures the other two sources
     don't: e.g. a caught-and-logged exception in a background task
     that never reports through health_check() or the bus.

Nothing here changes any component's behavior. It only reads
application_health_summary()'s existing output and taps signals (bus
delivery results, log records) that already exist.
"""
from __future__ import annotations

import asyncio
import logging
import time
import traceback
from dataclasses import dataclass, field
from typing import Optional

from ..models.events import RuntimeEvent, RuntimeEventKind
from .health import application_health_summary

logger = logging.getLogger("sam.watchdog")

DEFAULT_POLL_INTERVAL = 3.0

# Logger name prefixes we never forward as watchdog alerts -- noisy
# third-party/stdlib chatter that has nothing to do with component health,
# and in websockets'/asyncio's case, loggers that fire during totally
# normal connect/disconnect churn.
DEFAULT_IGNORED_PREFIXES = (
    "asyncio",
    "websockets",
    # Avoid recursive WATCHDOG_ALERT events when router delivery fails.
    "runtime.events",
    "urllib3",
    "PIL",
    "flet",
    "concurrent.futures",
)

# Identical (logger, message) pairs within this window are suppressed
# after the first, so a tight failure loop (e.g. a background task
# retrying every 100ms) produces one visible incident, not a flood.
DEFAULT_THROTTLE_SECONDS = 2.0
_THROTTLE_CACHE_MAX = 500


@dataclass
class _PollState:
    last_status: dict = field(default_factory=dict)   # componentId -> status
    poll_count: int = 0
    last_error: Optional[str] = None


class ComponentWatchdog:
    """Attach to a live RuntimeContext; start() begins continuous
    polling + log tapping; stop()/detach() cleanly reverse both.
    Idempotent start()/stop() so callers never need to track state.
    """

    def __init__(
        self,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        log_level: int = logging.WARNING,
        ignored_log_prefixes: tuple = DEFAULT_IGNORED_PREFIXES,
    ) -> None:
        self._poll_interval = poll_interval
        self._log_level = log_level
        self._ignored_log_prefixes = ignored_log_prefixes
        self._context = None
        self._task: Optional[asyncio.Task] = None
        self._log_handler: Optional["WatchdogLogHandler"] = None
        self._state = _PollState()
        self._attached = False

    
    def attach(self, context) -> None:
        """Wire this watchdog to a RuntimeContext. Idempotent."""
        if self._attached:
            return
        self._context = context
        self._attached = True

    def start(self) -> None:
        """Begin polling and start tapping the root logger. Safe to
        call more than once -- later calls are no-ops while already
        running.
        """
        if self._context is None:
            raise RuntimeError("ComponentWatchdog.start() called before attach(context)")

        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._poll_loop())

        if self._log_handler is None:
            self._log_handler = WatchdogLogHandler(
                self._context, level=self._log_level, ignored_prefixes=self._ignored_log_prefixes,
            )
            logging.getLogger().addHandler(self._log_handler)

        logger.info(
            "ComponentWatchdog started: poll_interval=%.1fs, log_level=%s",
            self._poll_interval, logging.getLevelName(self._log_level),
        )

    async def stop(self) -> None:
        """Reverse start(): cancel the poll task, detach the log
        handler. Safe to call multiple times / before start().
        """
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None

        if self._log_handler is not None:
            logging.getLogger().removeHandler(self._log_handler)
            self._log_handler = None

        logger.info("ComponentWatchdog stopped")

    def detach(self) -> None:
        self._context = None
        self._attached = False

    
    # Poll loop
    
    async def _poll_loop(self) -> None:
        while True:
            try:
                await self._poll_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # a polling hiccup must never kill the watchdog itself
                self._state.last_error = repr(exc)
                logger.warning("watchdog poll failed (continuing): %r", exc, exc_info=True)
            await asyncio.sleep(self._poll_interval)

    async def _poll_once(self) -> dict:
        """One poll iteration: fetch the current application health
        summary, diff it against the previous poll, publish per-component
        change events plus one full snapshot. Returns the summary so
        tests/callers can inspect it directly without going through
        the event router.
        """
        context = self._context
        summary = application_health_summary(context.application)
        self._state.poll_count += 1

        for entry in summary.get("components", []):
            component_id = entry.get("componentId")
            status = entry.get("status")
            previous = self._state.last_status.get(component_id)
            if component_id is not None and status != previous:
                await self._publish(RuntimeEvent(
                    kind=RuntimeEventKind.COMPONENT_HEALTH,
                    session_id=None,
                    payload={
                        "type": f"watchdog.status_change.{status}",
                        "channel": "watchdog",
                        "source": "watchdog.poll",
                        "componentId": component_id,
                        "status": status,
                        "previousStatus": previous,
                        "detail": entry.get("detail", ""),
                        "metrics": entry.get("metrics", {}),
                    },
                ))
                self._state.last_status[component_id] = status

        await self._publish(RuntimeEvent(
            kind=RuntimeEventKind.RUNTIME_STATUS,
            session_id=None,
            payload={
                "type": "watchdog_snapshot",
                "pollCount": self._state.poll_count,
                "generatedAt": time.time(),
                **summary,
            },
        ))
        return summary

    async def _publish(self, event: RuntimeEvent) -> None:
        try:
            await self._context.router.publish(event)
        except Exception as exc:  # publishing must never take the poll loop down
            logger.warning("watchdog publish failed for kind=%s: %r", event.kind.value, exc)

    
    @property
    def poll_count(self) -> int:
        return self._state.poll_count

    @property
    def last_known_status(self) -> dict:
        return dict(self._state.last_status)


class WatchdogLogHandler(logging.Handler):
    """Forwards WARNING+ log records from anywhere in the process to
    the watchdog feed. Never raises -- a logging handler that raises
    can spiral (Python's logging module calls handleError(), which
    itself may log), so every code path here is defensive.
    """

    def __init__(self, context, *, level: int = logging.WARNING, ignored_prefixes: tuple = DEFAULT_IGNORED_PREFIXES) -> None:
        super().__init__(level=level)
        self._context = context
        self._ignored_prefixes = ignored_prefixes
        self._in_emit = False  # reentrancy guard: publish_soon's own
        # warning-on-no-loop (runtime.events.router) must not re-enter this
        self._last_emit: dict = {}  # (logger_name, message) -> last emit time

    def emit(self, record: logging.LogRecord) -> None:
        if self._in_emit:
            return
        try:
            self._in_emit = True
            self._emit_inner(record)
        except Exception:
            pass  # a watchdog tap must never become a new source of failure
        finally:
            self._in_emit = False

    def _emit_inner(self, record: logging.LogRecord) -> None:
        if any(record.name == p or record.name.startswith(p + ".") for p in self._ignored_prefixes):
            return

        try:
            message = record.getMessage()
        except Exception:
            message = record.msg if isinstance(record.msg, str) else "<unformattable log message>"

        cache_key = (record.name, message)
        now = time.monotonic()
        last = self._last_emit.get(cache_key)
        if last is not None and (now - last) < DEFAULT_THROTTLE_SECONDS:
            return
        if len(self._last_emit) > _THROTTLE_CACHE_MAX:
            self._last_emit.clear()  # simple reset rather than an LRU -- this is a coarse safety valve, not precise accounting
        self._last_emit[cache_key] = now

        exc_summary = ""
        if record.exc_info:
            try:
                exc_summary = "".join(traceback.format_exception_only(*record.exc_info[:2])).strip()
            except Exception:
                exc_summary = ""

        payload = {
            "type": f"watchdog.log.{record.levelname.lower()}",
            "channel": "watchdog",
            "source": f"log:{record.name}",
            "logger": record.name,
            "level": record.levelname,
            "message": message[:400],
            "exception": exc_summary[:400],
            "loggedAt": record.created,
        }

        event = RuntimeEvent(kind=RuntimeEventKind.WATCHDOG_ALERT, session_id=None, payload=payload)

        router = getattr(self._context, "router", None)
        if router is None:
            return
        # publish_soon: this runs from logging.Handler.emit(), a plain
        # sync call that may happen from any thread/context, including
        # ones with no running event loop -- see EventRouter.publish_soon.
        router.publish_soon(event)


def start_watchdog(
    context,
    *,
    poll_interval: float = DEFAULT_POLL_INTERVAL,
    log_level: int = logging.WARNING,
) -> ComponentWatchdog:
    """Convenience one-liner for bootstrap.start_runtime(): attach +
    start in one call, return the live instance so the caller can
    store it on the context and stop() it later.
    """
    watchdog = ComponentWatchdog(poll_interval=poll_interval, log_level=log_level)
    watchdog.attach(context)
    watchdog.start()
    return watchdog
