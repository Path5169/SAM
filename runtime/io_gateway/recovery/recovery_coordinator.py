"""
RecoveryCoordinator: coordinates exchange recovery without making strategic decisions.

Schedules retries using exponential backoff.
Tracks retry state per exchange.
Recommends graceful degradation when retries are exhausted.
Escalates critical failures to the Reflex Engine.

Recovery maintains intake/output flow. It does not make strategic decisions.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Callable

from io_gateway.models.exchange import Exchange, ExchangeStatus
from io_gateway.regulation.policies import RegulationConfig

if TYPE_CHECKING:
    from io_gateway.interfaces.component_interfaces import ReflexEngineInterface

logger = logging.getLogger(__name__)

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

RetryCallback = Callable[[Exchange], None]


@dataclass
class RetryRecord:
    """Tracks retry state for one exchange."""

    exchange_id: str
    domain: str
    attempt: int
    next_retry_at: datetime
    max_attempts: int
    backoff_seconds: float
    original_direction: str


class RecoveryCoordinator:
    """
    Manages retry lifecycle for failed exchanges.

    Applies exponential backoff with jitter.
    Escalates to the Reflex Engine when consecutive failures exceed threshold.
    Supports graceful degradation by accumulating exhausted domains.
    """

    CRITICAL_CONSECUTIVE_FAILURES = 5

    def __init__(self, config: RegulationConfig) -> None:
        self._config = config
        self._pending: dict[str, RetryRecord] = {}
        self._exhausted_domains: set[str] = set()
        self._consecutive_failures: dict[str, int] = {}
        self._reflex_engine: ReflexEngineInterface | None = None
        self._on_retry_due: list[RetryCallback] = []

    def attach_reflex_engine(self, reflex_engine: ReflexEngineInterface) -> None:
        self._reflex_engine = reflex_engine

    def on_retry_due(self, callback: RetryCallback) -> None:
        """Register a callback invoked when a scheduled retry becomes due."""
        self._on_retry_due.append(callback)

    # Scheduling

    def schedule_output_retry(self, exchange: Exchange) -> RetryRecord | None:
        return self._schedule(exchange, max_attempts=3)

    def schedule_intake_retry(self, exchange: Exchange) -> RetryRecord | None:
        return self._schedule(exchange, max_attempts=5)

    def _schedule(self, exchange: Exchange, max_attempts: int) -> RetryRecord | None:
        existing = self._pending.get(exchange.id)
        attempt = (existing.attempt + 1) if existing else 1

        if attempt > max_attempts:
            self._pending.pop(exchange.id, None)
            self._mark_exhausted(exchange)
            return None

        backoff = self._compute_backoff(attempt)
        record = RetryRecord(
            exchange_id=exchange.id,
            domain=exchange.domain,
            attempt=attempt,
            next_retry_at=datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(seconds=backoff),
            max_attempts=max_attempts,
            backoff_seconds=backoff,
            original_direction=exchange.direction.name,
        )
        self._pending[exchange.id] = record
        exchange.mark_retrying()

        self._consecutive_failures[exchange.domain] = (
            self._consecutive_failures.get(exchange.domain, 0) + 1
        )
        self._check_critical_threshold(exchange.domain)

        logger.info(
            "Retry scheduled: exchange=%s domain=%s attempt=%d/%d backoff=%.1fs",
            exchange.id[:8],
            exchange.domain,
            attempt,
            max_attempts,
            backoff,
        )
        return record

    # Tick (called by IOGatewayCore on each cycle)

    async def tick(self) -> None:
        """Process all retries that have become due."""
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        due = [r for r in self._pending.values() if r.next_retry_at <= now]
        for record in due:
            self._pending.pop(record.exchange_id, None)
            logger.debug(
                "Retry due: exchange=%s domain=%s attempt=%d",
                record.exchange_id[:8],
                record.domain,
                record.attempt,
            )
            for cb in self._on_retry_due:
                try:
                    cb(self._stub_exchange(record))
                except Exception as exc:
                    logger.warning("Retry callback error: %s", exc)

    def record_recovery(self, domain: str) -> None:
        """Call this when an exchange for a domain succeeds after failures."""
        self._consecutive_failures.pop(domain, None)
        self._exhausted_domains.discard(domain)

    @property
    def pending_retries(self) -> list[RetryRecord]:
        return list(self._pending.values())

    @property
    def degraded_domains(self) -> set[str]:
        return frozenset(self._exhausted_domains)

    # Internal

    def _compute_backoff(self, attempt: int) -> float:
        raw = self._config.backoff_base_seconds * (
            self._config.backoff_multiplier ** (attempt - 1)
        )
        return min(raw, self._config.backoff_max_seconds)

    def _mark_exhausted(self, exchange: Exchange) -> None:
        self._exhausted_domains.add(exchange.domain)
        logger.warning(
            "Exchange retry exhausted: domain=%s: domain marked as degraded.",
            exchange.domain,
        )

    def _check_critical_threshold(self, domain: str) -> None:
        count = self._consecutive_failures.get(domain, 0)
        if count >= self.CRITICAL_CONSECUTIVE_FAILURES and self._reflex_engine:
            _track_bg_task(asyncio.create_task(
                self._escalate(domain, count),
                name=f"recovery:escalate:{domain}",
            ))

    async def _escalate(self, domain: str, count: int) -> None:
        try:
            await self._reflex_engine.report_critical_exchange_failure(  # type: ignore[union-attr]
                domain=domain,
                consecutive_failures=count,
                metadata={"degraded": domain in self._exhausted_domains},
            )
            logger.warning(
                "Critical failure escalated to ReflexEngine: domain=%s failures=%d",
                domain,
                count,
            )
        except Exception as exc:
            logger.error("ReflexEngine escalation failed: %s", exc)

    @staticmethod
    def _stub_exchange(record: RetryRecord) -> Exchange:
        """Reconstruct a minimal Exchange shell for retry callbacks."""
        from io_gateway.models.exchange import (
            ExchangeDirection,
            ExchangePayload,
        )

        direction = (
            ExchangeDirection.INTAKE
            if record.original_direction == "INTAKE"
            else ExchangeDirection.OUTPUT
        )
        return Exchange(
            id=record.exchange_id,
            direction=direction,
            domain=record.domain,
            payload=ExchangePayload(raw=b"", content_type="application/octet-stream"),
            status=ExchangeStatus.RETRYING,
            retry_count=record.attempt,
        )
