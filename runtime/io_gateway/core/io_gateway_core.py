"""
IOGatewayCore: the central coordinator of all exchange activity.

Coordinates the IntakeEngine, OutputEngine, ConnectionManager, ExchangeRegulator,
ExchangeHealthMonitor, RecoveryCoordinator, ExchangeRegistry, and Diagnostics.

Routes incoming exchanges to appropriate components.
Dispatches approved output exchanges.
Participates in application lifecycle.
Signals health events through the Event Bus.

The IOGatewayCore exchanges.
It does not think. It does not decide. It processes.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from io_gateway.connection.connection_manager import ConnectionManager
from io_gateway.core.state import IntakeThrottleMode, IOGatewayState
from io_gateway.diagnostics.diagnostics import Diagnostics
from io_gateway.health.health_monitor import ExchangeHealthMonitor
from io_gateway.intake.intake_engine import IntakeEngine
from io_gateway.interfaces.component_interfaces import (
    BrainInterface,
    ResourceBusInterface,
    DigestiveSystemInterface,
    EndocrineSystemInterface,
    ThreatMonitorGateway,
    EventBusInterface,
    ReflexEngineInterface,
)
from io_gateway.lifecycle.lifecycle_participant import (
    LifecycleParticipant,
    LifecyclePhase,
)
from io_gateway.models.exchange import Exchange, ExchangeDirection
from io_gateway.models.health import GatewayHealth
from io_gateway.output.output_engine import OutputEngine
from io_gateway.recovery.recovery_coordinator import RecoveryCoordinator
from io_gateway.registry.exchange_registry import ExchangeRegistry
from io_gateway.regulation.exchange_regulator import ExchangeRegulator

logger = logging.getLogger(__name__)

_bg_tasks: set[asyncio.Task] = set()


def _track_bg_task(task: asyncio.Task) -> asyncio.Task:
    """Hold a strong reference to a fire-and-forget task so it isn't
    garbage-collected mid-flight (asyncio's event loop only holds a weak
    reference to Tasks -- see the asyncio docs' own warning on
    create_task), and log if it raised, since nothing else awaits a
    fire-and-forget task's result."""
    _bg_tasks.add(task)

    def _on_done(t: asyncio.Task) -> None:
        _bg_tasks.discard(t)
        if not t.cancelled() and t.exception() is not None:
            logger.error("background task %r failed: %r", t.get_name(), t.exception())

    task.add_done_callback(_on_done)
    return task

# Domains routed to the Ingestion for informational processing.
_DIGESTIVE_DOMAINS = frozenset({"network.api", "stream.event", "knowledge.feed"})

# How long (seconds) to wait for queues to drain on shutdown.
_SHUTDOWN_DRAIN_TIMEOUT = 10.0

# How long between recovery ticks (seconds).
_RECOVERY_TICK_INTERVAL = 1.0

# How long between endocrine sync checks (seconds).
_ENDOCRINE_SYNC_INTERVAL = 5.0


class IOGatewayCore(LifecycleParticipant):
    """
    The I/O boundary of SAM.

    Wires together every gateway subsystem and drives the intake/output cycle:
    - Pulls intake exchanges from the IntakeEngine.
    - Routes each intake to the appropriate component interface.
    - Accepts output exchanges from external callers and enqueues them.
    - Ticks the RecoveryCoordinator to process retries.
    - Propagates health changes through the EventBus.
    - Adapts intake/output flow mode from Endocrine signals.

    Construction requires the core subsystems. Component interfaces are optional
    and attached separately, allowing the application to be assembled incrementally.
    """

    def __init__(
        self,
        intake_engine: IntakeEngine,
        output_engine: OutputEngine,
        connection_manager: ConnectionManager,
        regulator: ExchangeRegulator,
        monitor: ExchangeHealthMonitor,
        recovery: RecoveryCoordinator,
        registry: ExchangeRegistry,
        diagnostics: Diagnostics,
    ) -> None:
        self._intake = intake_engine
        self._output = output_engine
        self._connections = connection_manager
        self._regulator = regulator
        self._monitor = monitor
        self._recovery = recovery
        self._registry = registry
        self._diagnostics = diagnostics

        # Optional component interfaces
        self._event_bus: EventBusInterface | None = None
        self._brain: BrainInterface | None = None
        self._digestive: DigestiveSystemInterface | None = None
        self._circulatory: ResourceBusInterface | None = None
        self._endocrine: EndocrineSystemInterface | None = None
        self._reflex_engine: ReflexEngineInterface | None = None
        self._threat_monitor: ThreatMonitorGateway | None = None

        self._state = IOGatewayState()
        self._tasks: list[asyncio.Task[Any]] = []
        self._running = False

        # Wire health change notifications
        self._monitor.on_health_change(self._on_health_change)

    # Component interface attachment

    def attach_event_bus(self, ns: EventBusInterface) -> None:
        self._event_bus = ns

    def attach_brain(self, brain: BrainInterface) -> None:
        self._brain = brain

    def attach_digestive(self, digestive: DigestiveSystemInterface) -> None:
        self._digestive = digestive

    def attach_circulatory(self, circulatory: ResourceBusInterface) -> None:
        self._circulatory = circulatory

    def attach_endocrine(self, endocrine: EndocrineSystemInterface) -> None:
        self._endocrine = endocrine
        self._regulator.attach_endocrine(endocrine)

    def attach_reflex_engine(self, spinal: ReflexEngineInterface) -> None:
        self._reflex_engine = spinal
        self._recovery.attach_reflex_engine(spinal)

    def attach_threat_monitor(self, threat_monitor: ThreatMonitorGateway) -> None:
        self._threat_monitor = threat_monitor

    # Output API (called by Brain / Actuation)

    async def enqueue_output(self, exchange: Exchange) -> None:
        """
        Accept an outgoing Exchange for dispatch.
        Called when the Brain has decided to send something to the external world.
        The IOGateway does not question the decision: it dispatches it.
        """
        if exchange.direction != ExchangeDirection.OUTPUT:
            raise ValueError("Only OUTPUT exchanges may be enqueued here.")
        await self._output.enqueue(exchange)
        logger.debug("Output enqueued: domain=%s id=%s", exchange.domain, exchange.id[:8])

    # State queries

    @property
    def state(self) -> IOGatewayState:
        self._state.in_flight_count = self._diagnostics.in_flight_count()
        self._state.pending_retries = len(self._recovery.pending_retries)
        self._state.degraded_domains = list(self._recovery.degraded_domains)
        self._state.health = self._monitor.current_status
        return self._state

    def current_phase(self) -> LifecyclePhase:
        return self._state.phase

    # LifecycleParticipant

    async def on_initialize(self) -> None:
        logger.info("IOGatewayCore: initializing.")
        self._state.phase = LifecyclePhase.INITIALIZING
        self._state.active_intake_domains = self._intake.registered_domains
        self._state.active_output_domains = self._output.registered_domains

    async def on_activate(self) -> None:
        logger.info("IOGatewayCore: activating.")
        self._state.phase = LifecyclePhase.ACTIVE
        self._running = True

        await self._intake.start()
        await self._output.start()

        self._tasks = [
            asyncio.create_task(self._intake_loop(), name="resp:intake"),
            asyncio.create_task(self._recovery_loop(), name="resp:recovery"),
            asyncio.create_task(self._endocrine_loop(), name="resp:endocrine"),
        ]
        logger.info("IOGatewayCore: intake/output flow.")

    async def on_suspend(self) -> None:
        logger.info("IOGatewayCore: suspending.")
        self._state.phase = LifecyclePhase.SUSPENDED
        self._state.mode = IntakeThrottleMode.MINIMAL
        await self._intake.stop()

    async def on_resume(self) -> None:
        logger.info("IOGatewayCore: resuming.")
        self._state.phase = LifecyclePhase.RESUMING
        await self._intake.start()
        self._state.phase = LifecyclePhase.ACTIVE
        self._state.mode = IntakeThrottleMode.NORMAL

    async def on_shutdown(self) -> None:
        logger.info("IOGatewayCore: shutting down.")
        self._state.phase = LifecyclePhase.SHUTDOWN
        self._running = False

        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()

        await self._intake.stop()
        await self._output.stop()
        logger.info("IOGatewayCore: shutdown complete.")

    # Internal loops

    async def _intake_loop(self) -> None:
        """Pull validated intake exchanges and route them to components."""
        while self._running:
            try:
                exchange = await self._intake.next_exchange(timeout=0.05)
                if exchange is None:
                    continue
                await self._route_intake(exchange)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.error("Intake loop error: %s", exc, exc_info=True)

    async def _recovery_loop(self) -> None:
        """Tick the recovery coordinator to process due retries."""
        while self._running:
            try:
                await asyncio.sleep(_RECOVERY_TICK_INTERVAL)
                await self._recovery.tick()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.error("Recovery loop error: %s", exc, exc_info=True)

    async def _endocrine_loop(self) -> None:
        """Periodically sync intake/output flow mode with Regulation state."""
        while self._running:
            try:
                await asyncio.sleep(_ENDOCRINE_SYNC_INTERVAL)
                if self._endocrine is not None:
                    modifier = self._endocrine.get_io_throttle_modifier()
                    self._state.update_mode_from_endocrine(modifier)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("Endocrine sync error: %s", exc)

    # Intake routing

    async def _route_intake(self, exchange: Exchange) -> None:
        """
        Route an intake exchange to the appropriate component(s).

        Routing is domain-driven, not content-driven. The IOGateway
        does not read the payload to decide where to send it.
        """
        try:
            # All intake enters circulation first.
            if self._circulatory:
                await self._circulatory.circulate(exchange)

            # Informational domains go to the Ingestion.
            if exchange.domain in _DIGESTIVE_DOMAINS and self._digestive:
                await self._digestive.receive_for_digestion(exchange)

            # Everything reaches the Brain as well.
            if self._brain:
                await self._brain.receive_intake(exchange)

            exchange.complete()
            self._monitor.record_exchange_completed(exchange)
            self._diagnostics.record_exchange_completed(exchange)

            # Signal the successful exchange to the Event Bus.
            await self._signal_event(
                "intake.completed",
                exchange.id,
                exchange.domain,
                {"domain": exchange.domain, "source": exchange.source},
            )

        except Exception as exc:
            exchange.fail(str(exc))
            self._monitor.record_intake_failure(exchange.domain, str(exc))
            self._diagnostics.record_exchange_completed(exchange)
            self._recovery.schedule_intake_retry(exchange)
            logger.error(
                "Intake routing failed: domain=%s id=%s error=%s",
                exchange.domain,
                exchange.id[:8],
                exc,
            )
            await self._check_threat_escalation(exchange, str(exc))

    # Health observation

    def _on_health_change(
        self,
        previous: GatewayHealth,
        current: GatewayHealth,
    ) -> None:
        _track_bg_task(asyncio.create_task(
            self._propagate_health_change(previous, current),
            name="resp:health-signal",
        ))

    async def _propagate_health_change(
        self,
        previous: GatewayHealth,
        current: GatewayHealth,
    ) -> None:
        report = self._monitor.get_report()
        if self._event_bus:
            try:
                await self._event_bus.signal_health_change(
                    previous_status=previous.name,
                    current_status=current.name,
                    report_summary={
                        "failure_rate": report.metrics.failure_rate,
                        "avg_latency_ms": report.metrics.avg_latency_ms,
                        "issues": report.issues,
                    },
                )
            except Exception as exc:
                logger.warning("Event Bus health signal failed: %s", exc)

        if current == GatewayHealth.CRITICAL and self._threat_monitor:
            _track_bg_task(asyncio.create_task(
                self._threat_monitor.query_health_assessment(report),
                name="resp:threat-monitor-health",
            ))

    # Threat escalation

    async def _check_threat_escalation(
        self, exchange: Exchange, error: str
    ) -> None:
        if self._threat_monitor is None:
            return
        domain_health = self._monitor.get_report().domain_health.get(exchange.domain)
        if domain_health in (GatewayHealth.UNSTABLE, GatewayHealth.CRITICAL):
            _track_bg_task(asyncio.create_task(
                self._threat_monitor.report_exchange_anomaly(
                    domain=exchange.domain,
                    anomaly_type="repeated_failure",
                    exchange_id=exchange.id,
                    details={"error": error, "health": domain_health.name},
                ),
                name="resp:threat-monitor-anomaly",
            ))

    # Event Bus signaling

    async def _signal_event(
        self,
        event_type: str,
        exchange_id: str,
        domain: str,
        metadata: dict[str, Any],
    ) -> None:
        if self._event_bus is None:
            return
        try:
            await self._event_bus.signal_exchange_event(
                event_type=event_type,
                exchange_id=exchange_id,
                domain=domain,
                metadata=metadata,
            )
        except Exception as exc:
            logger.warning("Event Bus signal failed: %s", exc)
