"""
Diagnostics: provides visibility into io gateway behaviour.

Records exchange events, tracks throughput, accumulates histories,
and exposes structured reports.

The IOGateway should be understandable and debuggable.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from io_gateway.models.exchange import Exchange, ExchangeDirection, ExchangeStatus

logger = logging.getLogger(__name__)

_MAX_HISTORY = 1_000


@dataclass
class ExchangeRecord:
    """A completed exchange event stored in history."""

    exchange_id: str
    direction: str
    domain: str
    status: str
    source: str | None
    destination: str | None
    duration_ms: float | None
    retry_count: int
    error: str | None
    created_at: datetime
    completed_at: datetime | None


@dataclass
class RejectionRecord:
    domain: str
    direction: str
    reason: str
    occurred_at: datetime = field(default_factory=(lambda: datetime.now(timezone.utc).replace(tzinfo=None)))


@dataclass
class DiagnosticsReport:
    """Full snapshot of io gateway telemetry."""

    generated_at: datetime
    total_exchanges: int
    total_intake: int
    total_output: int
    total_completed: int
    total_failed: int
    total_rejected: int
    total_retries: int
    avg_latency_ms: float
    peak_latency_ms: float
    throughput_per_minute: float
    domain_stats: dict[str, dict[str, Any]]
    recent_failures: list[ExchangeRecord]
    recent_rejections: list[RejectionRecord]


class Diagnostics:
    """
    Central telemetry collector for the IOGateway.

    All engines and coordinators write here.
    The IOGatewayCore and external observers read from here.
    """

    def __init__(self, history_size: int = _MAX_HISTORY) -> None:
        self._history: deque[ExchangeRecord] = deque(maxlen=history_size)
        self._rejections: deque[RejectionRecord] = deque(maxlen=history_size)
        self._in_flight: dict[str, Exchange] = {}
        self._domain_stats: dict[str, dict[str, Any]] = {}
        self._total_completed = 0
        self._total_failed = 0
        self._total_rejected = 0
        self._total_retries = 0
        self._latencies: deque[float] = deque(maxlen=history_size)
        self._started_at = datetime.now(timezone.utc).replace(tzinfo=None)

    # Write API (called by Engines)

    def record_exchange_started(self, exchange: Exchange) -> None:
        self._in_flight[exchange.id] = exchange
        self._ensure_domain(exchange.domain)
        stats = self._domain_stats[exchange.domain]
        if exchange.direction == ExchangeDirection.INTAKE:
            stats["total_intake"] = stats.get("total_intake", 0) + 1
        else:
            stats["total_output"] = stats.get("total_output", 0) + 1

    def record_exchange_completed(self, exchange: Exchange) -> None:
        self._in_flight.pop(exchange.id, None)
        self._ensure_domain(exchange.domain)
        stats = self._domain_stats[exchange.domain]

        record = ExchangeRecord(
            exchange_id=exchange.id,
            direction=exchange.direction.name,
            domain=exchange.domain,
            status=exchange.status.name,
            source=exchange.source,
            destination=exchange.destination,
            duration_ms=exchange.duration_ms,
            retry_count=exchange.retry_count,
            error=exchange.error,
            created_at=exchange.created_at,
            completed_at=exchange.completed_at,
        )
        self._history.append(record)

        if exchange.status == ExchangeStatus.COMPLETED:
            self._total_completed += 1
            stats["completed"] = stats.get("completed", 0) + 1
            if exchange.duration_ms is not None:
                self._latencies.append(exchange.duration_ms)
                stats["latency_samples"] = stats.get("latency_samples", 0) + 1
        elif exchange.status == ExchangeStatus.FAILED:
            self._total_failed += 1
            stats["failed"] = stats.get("failed", 0) + 1
        elif exchange.status == ExchangeStatus.REJECTED:
            self._total_rejected += 1
            stats["rejected"] = stats.get("rejected", 0) + 1

        if exchange.retry_count > 0:
            self._total_retries += exchange.retry_count
            stats["retries"] = stats.get("retries", 0) + exchange.retry_count

    def record_rejected_intake(self, domain: str, reason: str) -> None:
        self._rejections.append(
            RejectionRecord(domain=domain, direction="intake", reason=reason)
        )
        self._total_rejected += 1
        self._ensure_domain(domain)
        self._domain_stats[domain]["rejected"] = (
            self._domain_stats[domain].get("rejected", 0) + 1
        )

    def record_rejected_output(self, domain: str, reason: str) -> None:
        self._rejections.append(
            RejectionRecord(domain=domain, direction="output", reason=reason)
        )
        self._total_rejected += 1

    # Read API

    def generate_report(self) -> DiagnosticsReport:
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        elapsed_minutes = max(
            (now - self._started_at).total_seconds() / 60.0, 0.001
        )
        total = self._total_completed + self._total_failed + self._total_rejected
        avg_latency = (
            sum(self._latencies) / len(self._latencies) if self._latencies else 0.0
        )
        peak_latency = max(self._latencies) if self._latencies else 0.0

        recent_failures = [
            r for r in reversed(self._history)
            if r.status == ExchangeStatus.FAILED.name
        ][:20]

        return DiagnosticsReport(
            generated_at=now,
            total_exchanges=total,
            total_intake=sum(
                s.get("total_intake", 0) for s in self._domain_stats.values()
            ),
            total_output=sum(
                s.get("total_output", 0) for s in self._domain_stats.values()
            ),
            total_completed=self._total_completed,
            total_failed=self._total_failed,
            total_rejected=self._total_rejected,
            total_retries=self._total_retries,
            avg_latency_ms=avg_latency,
            peak_latency_ms=peak_latency,
            throughput_per_minute=total / elapsed_minutes,
            domain_stats=dict(self._domain_stats),
            recent_failures=recent_failures,
            recent_rejections=list(self._rejections)[-20:],
        )

    def exchange_history(
        self,
        domain: str | None = None,
        status: str | None = None,
        limit: int = 100,
    ) -> list[ExchangeRecord]:
        results = list(reversed(self._history))
        if domain:
            results = [r for r in results if r.domain == domain]
        if status:
            results = [r for r in results if r.status == status]
        return results[:limit]

    def in_flight_count(self) -> int:
        return len(self._in_flight)

    # Internal

    def _ensure_domain(self, domain: str) -> None:
        if domain not in self._domain_stats:
            self._domain_stats[domain] = {}
