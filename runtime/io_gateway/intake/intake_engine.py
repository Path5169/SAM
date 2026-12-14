"""
IntakeEngine: manages all registered intake providers.

Runs each provider as an independent task, collects RawIntake, validates
exchange eligibility via the Regulator, wraps in Exchange objects, and
delivers them through an internal queue for the IOGatewayCore to route.

The IntakeEngine receives. It does not interpret.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from io_gateway.intake.intake_provider import IntakeProvider, RawIntake
from io_gateway.models.exchange import (
    Exchange,
    ExchangeDirection,
    ExchangeStatus,
)

if TYPE_CHECKING:
    from io_gateway.diagnostics.diagnostics import Diagnostics
    from io_gateway.health.health_monitor import ExchangeHealthMonitor
    from io_gateway.regulation.exchange_regulator import ExchangeRegulator

logger = logging.getLogger(__name__)


class IntakeEngine:
    """
    Orchestrates all intake providers.

    Providers run concurrently. Each failed provider is isolated:
    its failure does not disrupt intake from other providers.
    """

    def __init__(
        self,
        regulator: ExchangeRegulator,
        monitor: ExchangeHealthMonitor,
        diagnostics: Diagnostics,
        queue_size: int = 512,
    ) -> None:
        self._regulator = regulator
        self._monitor = monitor
        self._diagnostics = diagnostics
        self._providers: dict[str, IntakeProvider] = {}
        self._queue: asyncio.Queue[Exchange] = asyncio.Queue(maxsize=queue_size)
        self._tasks: list[asyncio.Task[None]] = []
        self._running = False

    # Provider registration

    def register(self, provider: IntakeProvider) -> None:
        if provider.domain in self._providers:
            raise ValueError(
                f"Intake provider already registered for domain '{provider.domain}'."
            )
        self._providers[provider.domain] = provider
        logger.info("Intake provider registered: %s", provider.domain)

    def unregister(self, domain: str) -> None:
        self._providers.pop(domain, None)
        logger.info("Intake provider unregistered: %s", domain)

    @property
    def registered_domains(self) -> list[str]:
        return list(self._providers)

    # Lifecycle

    async def start(self) -> None:
        self._running = True
        for provider in self._providers.values():
            task = asyncio.create_task(
                self._run_provider(provider),
                name=f"intake:{provider.domain}",
            )
            self._tasks.append(task)
        logger.info("IntakeEngine started with %d provider(s).", len(self._providers))

    async def stop(self) -> None:
        self._running = False
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
        logger.info("IntakeEngine stopped.")

    # Exchange stream (consumed by IOGatewayCore)

    async def next_exchange(self, timeout: float = 0.05) -> Exchange | None:
        """
        Returns the next validated intake Exchange, or None if the queue is
        empty within the timeout. Non-blocking from the caller's perspective.
        """
        try:
            return await asyncio.wait_for(self._queue.get(), timeout=timeout)
        except asyncio.TimeoutError:
            return None

    # Internal provider runner

    async def _run_provider(self, provider: IntakeProvider) -> None:
        try:
            await provider.connect()
            logger.debug("Provider connected: %s", provider.domain)
            async for raw in provider.intake_stream():
                if not self._running:
                    break
                exchange = await self._process_raw(raw)
                if exchange is not None:
                    await self._queue.put(exchange)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.error(
                "Intake provider '%s' encountered an error: %s",
                provider.domain,
                exc,
                exc_info=True,
            )
            self._monitor.record_intake_failure(provider.domain, str(exc))
        finally:
            try:
                await provider.disconnect()
            except Exception:
                pass
            logger.debug("Provider disconnected: %s", provider.domain)

    async def _process_raw(self, raw: RawIntake) -> Exchange | None:
        permitted, reason = await self._regulator.permit_intake(raw.domain)
        if not permitted:
            self._diagnostics.record_rejected_intake(raw.domain, reason)
            logger.debug(
                "Intake rejected by regulator: domain=%s reason=%s",
                raw.domain,
                reason,
            )
            return None

        exchange = Exchange(
            direction=ExchangeDirection.INTAKE,
            domain=raw.domain,
            payload=raw.payload,
            source=raw.source,
            metadata=raw.metadata,
            status=ExchangeStatus.IN_PROGRESS,
        )
        self._monitor.record_intake_started(exchange)
        self._diagnostics.record_exchange_started(exchange)
        return exchange
