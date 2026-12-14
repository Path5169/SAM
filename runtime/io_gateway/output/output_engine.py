"""
OutputEngine: dispatches outgoing exchange payloads through registered channels.

Accepts Exchange objects from the IOGatewayCore's output queue,
selects the appropriate channel by domain, and delivers the payload.

The OutputEngine exports. It does not determine intent.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from io_gateway.models.exchange import Exchange
from io_gateway.output.output_channel import OutputChannel, OutputPackage

if TYPE_CHECKING:
    from io_gateway.diagnostics.diagnostics import Diagnostics
    from io_gateway.health.health_monitor import ExchangeHealthMonitor
    from io_gateway.recovery.recovery_coordinator import RecoveryCoordinator
    from io_gateway.regulation.exchange_regulator import ExchangeRegulator

logger = logging.getLogger(__name__)


class OutputEngine:
    """
    Routes and dispatches outgoing exchanges through domain-specific channels.

    Unknown domains are rejected with a clear failure reason.
    Channel errors are captured in the Exchange without propagating upward.
    """

    def __init__(
        self,
        regulator: ExchangeRegulator,
        monitor: ExchangeHealthMonitor,
        recovery: RecoveryCoordinator,
        diagnostics: Diagnostics,
    ) -> None:
        self._regulator = regulator
        self._monitor = monitor
        self._recovery = recovery
        self._diagnostics = diagnostics
        self._channels: dict[str, OutputChannel] = {}
        self._queue: asyncio.Queue[Exchange] = asyncio.Queue(maxsize=512)
        self._dispatch_task: asyncio.Task[None] | None = None
        self._running = False

    # Channel registration

    def register(self, channel: OutputChannel) -> None:
        if channel.domain in self._channels:
            raise ValueError(
                f"Output channel already registered for domain '{channel.domain}'."
            )
        self._channels[channel.domain] = channel
        logger.info("Output channel registered: %s", channel.domain)

    def unregister(self, domain: str) -> None:
        self._channels.pop(domain, None)
        logger.info("Output channel unregistered: %s", domain)

    @property
    def registered_domains(self) -> list[str]:
        return list(self._channels)

    # Lifecycle

    async def start(self) -> None:
        self._running = True
        for channel in self._channels.values():
            await channel.connect()
        self._dispatch_task = asyncio.create_task(
            self._dispatch_loop(), name="output:dispatch"
        )
        logger.info("OutputEngine started with %d channel(s).", len(self._channels))

    async def stop(self) -> None:
        self._running = False
        if self._dispatch_task:
            self._dispatch_task.cancel()
            await asyncio.gather(self._dispatch_task, return_exceptions=True)
        for channel in self._channels.values():
            try:
                await channel.disconnect()
            except Exception:
                pass
        logger.info("OutputEngine stopped.")

    # Enqueuing (called by IOGatewayCore)

    async def enqueue(self, exchange: Exchange) -> None:
        """Accept an outgoing Exchange for dispatch. Non-blocking up to queue capacity."""
        await self._queue.put(exchange)

    # Internal dispatch loop

    async def _dispatch_loop(self) -> None:
        while self._running:
            try:
                exchange = await asyncio.wait_for(self._queue.get(), timeout=0.05)
                await self._dispatch(exchange)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.error("Dispatch loop error: %s", exc, exc_info=True)

    async def _dispatch(self, exchange: Exchange) -> None:
        permitted, reason = await self._regulator.permit_output(exchange.domain)
        if not permitted:
            exchange.reject(f"Output regulator denied: {reason}")
            self._diagnostics.record_exchange_completed(exchange)
            logger.debug("Output rejected by regulator: %s", reason)
            return

        channel = self._channels.get(exchange.domain)
        if channel is None:
            exchange.fail(f"No output channel registered for domain '{exchange.domain}'.")
            self._diagnostics.record_exchange_completed(exchange)
            self._monitor.record_output_failure(exchange.domain, "no channel")
            logger.warning("No channel for output domain '%s'.", exchange.domain)
            return

        package = OutputPackage(
            destination=exchange.destination or "unknown",
            payload=exchange.payload,
            domain=exchange.domain,
            exchange_id=exchange.id,
            metadata=exchange.metadata,
        )

        exchange.begin()
        try:
            result = await channel.send(package)
            if result.success:
                exchange.complete()
                self._monitor.record_output_completed(exchange)
            else:
                exchange.fail(result.error or "channel reported failure")
                self._monitor.record_output_failure(exchange.domain, result.error or "")
                self._recovery.schedule_output_retry(exchange)
        except Exception as exc:
            exchange.fail(str(exc))
            self._monitor.record_output_failure(exchange.domain, str(exc))
            self._recovery.schedule_output_retry(exchange)
            logger.error(
                "Output dispatch failed for domain '%s': %s",
                exchange.domain,
                exc,
                exc_info=True,
            )
        finally:
            self._diagnostics.record_exchange_completed(exchange)
