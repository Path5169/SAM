"""
runtime/core/hardening.py

Phase 10: Production hardening utilities.

Provides:
  - retry_async: exponential backoff retry for LLM / network calls
  - CircuitBreaker: prevent cascade failures when a subsystem is down
  - timeout_guard: asyncio.wait_for wrapper that never raises TimeoutError silently
  - safe_call: wraps any async function so exceptions never propagate
  - Graceful resource cleanup via CleanupRegistry

These are used by:
  - bootstrap.py: startup retry for component initialization
  - planner.py: LLM path retry (replaces manual _llm_failure_count logic)
  - voice runtime: STT/TTS retry
  - Any integration bridge with flaky network dependencies
"""
from __future__ import annotations

import asyncio
import functools
import logging
import time
from typing import Any, Awaitable, Callable, Optional, TypeVar

_log = logging.getLogger("sam.hardening")
T = TypeVar("T")


# Retry decorator

def retry_async(
    max_attempts:   int   = 3,
    initial_delay:  float = 0.5,
    backoff_factor: float = 2.0,
    max_delay:      float = 10.0,
    exceptions:     tuple = (Exception,),
    on_failure:     Optional[Callable[[int, Exception], None]] = None,
):
    """
    Exponential backoff retry decorator for async functions.

    Usage:
        @retry_async(max_attempts=3, exceptions=(ConnectionError,))
        async def call_llm(...):
            ...
    """
    def decorator(fn: Callable[..., Awaitable[T]]) -> Callable[..., Awaitable[T]]:
        @functools.wraps(fn)
        async def wrapper(*args: Any, **kwargs: Any) -> T:
            delay = initial_delay
            for attempt in range(1, max_attempts + 1):
                try:
                    return await fn(*args, **kwargs)
                except exceptions as exc:
                    if attempt == max_attempts:
                        _log.error(
                            "[retry] %s exhausted %d attempts, last error: %s",
                            fn.__name__, max_attempts, exc,
                        )
                        raise
                    if on_failure:
                        on_failure(attempt, exc)
                    _log.warning(
                        "[retry] %s attempt %d/%d failed: %s. Retrying in %.1fs",
                        fn.__name__, attempt, max_attempts, exc, delay,
                    )
                    await asyncio.sleep(delay)
                    delay = min(delay * backoff_factor, max_delay)
            raise RuntimeError("retry_async: unreachable")
        return wrapper
    return decorator


# Circuit breaker

class CircuitBreaker:
    """
    Classic circuit breaker: prevents cascade failures.

    States: CLOSED (normal) → OPEN (failing) → HALF_OPEN (probing)

    Usage:
        breaker = CircuitBreaker(name="llm", failure_threshold=3)

        async def call_llm():
            if not breaker.allow():
                raise RuntimeError("LLM circuit open")
            try:
                result = await _do_llm_call()
                breaker.success()
                return result
            except Exception as exc:
                breaker.failure(exc)
                raise
    """

    CLOSED    = "CLOSED"
    OPEN      = "OPEN"
    HALF_OPEN = "HALF_OPEN"

    def __init__(
        self,
        name:              str,
        failure_threshold: int   = 3,
        recovery_timeout:  float = 60.0,
    ) -> None:
        self.name              = name
        self._threshold        = failure_threshold
        self._recovery_timeout = recovery_timeout
        self._state            = self.CLOSED
        self._failure_count    = 0
        self._last_failure_ts  = 0.0
        self._total_opens      = 0

    def allow(self) -> bool:
        """Return True if the call should proceed."""
        if self._state == self.CLOSED:
            return True
        if self._state == self.OPEN:
            elapsed = time.time() - self._last_failure_ts
            if elapsed >= self._recovery_timeout:
                self._state = self.HALF_OPEN
                _log.info("[circuit:%s] → HALF_OPEN (probing)", self.name)
                return True
            return False
        # HALF_OPEN: allow one probe
        return True

    def success(self) -> None:
        if self._state != self.CLOSED:
            _log.info("[circuit:%s] → CLOSED (recovered)", self.name)
        self._state         = self.CLOSED
        self._failure_count = 0

    def failure(self, exc: Exception = None) -> None:
        self._failure_count   += 1
        self._last_failure_ts  = time.time()
        if self._state == self.HALF_OPEN:
            self._state = self.OPEN
            _log.warning("[circuit:%s] probe failed, → OPEN: %s", self.name, exc)
        elif self._failure_count >= self._threshold:
            self._state      = self.OPEN
            self._total_opens += 1
            _log.error(
                "[circuit:%s] → OPEN after %d failures: %s",
                self.name, self._failure_count, exc,
            )

    @property
    def is_open(self) -> bool:
        return self._state == self.OPEN

    def status(self) -> dict:
        return {
            "name":          self.name,
            "state":         self._state,
            "failures":      self._failure_count,
            "total_opens":   self._total_opens,
            "threshold":     self._threshold,
        }


# Timeout guard

async def timeout_guard(
    coro:        Awaitable[T],
    timeout_s:   float,
    fallback:    T | None = None,
    label:       str      = "operation",
) -> T | None:
    """
    Runs `coro` with a timeout. Returns `fallback` on timeout instead of
    raising TimeoutError silently: the caller always gets a usable result.
    """
    try:
        return await asyncio.wait_for(coro, timeout=timeout_s)
    except asyncio.TimeoutError:
        _log.warning("[timeout] %s exceeded %.1fs: returning fallback", label, timeout_s)
        return fallback
    except Exception as exc:
        _log.error("[timeout_guard] %s raised: %s", label, exc)
        return fallback


# Safe call

async def safe_call(
    coro:     Awaitable[T],
    fallback: T | None = None,
    label:    str      = "call",
) -> T | None:
    """
    Run `coro` and return fallback if it raises. Never propagates.
    Use for non-critical background operations.
    """
    try:
        return await coro
    except Exception as exc:
        _log.debug("[safe_call] %s failed: %s", label, exc)
        return fallback


# Cleanup registry

class CleanupRegistry:
    """
    Collects shutdown callbacks so every component can register its
    own cleanup without bootstrap.py needing to know every component.

    Usage:
        registry = CleanupRegistry()
        registry.register("brain", brain.deactivate)

        # On shutdown:
        await registry.shutdown_all()
    """

    def __init__(self) -> None:
        self._callbacks: list[tuple[str, Callable]] = []

    def register(self, name: str, fn: Callable[[], Awaitable[None] | None]) -> None:
        self._callbacks.append((name, fn))

    async def shutdown_all(self, timeout_s: float = 5.0) -> None:
        for name, fn in reversed(self._callbacks):
            try:
                result = fn()
                if asyncio.iscoroutine(result):
                    await asyncio.wait_for(result, timeout=timeout_s)
                _log.debug("[cleanup] %s shutdown OK", name)
            except asyncio.TimeoutError:
                _log.warning("[cleanup] %s shutdown timed out", name)
            except Exception as exc:
                _log.warning("[cleanup] %s shutdown error: %s", name, exc)
