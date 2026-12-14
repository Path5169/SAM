"""
Interfaces that define what the IOGateway expects from existing components.

These are contracts only. Each component implements these interfaces independently.
The IOGateway depends on abstractions, never on component implementations.

The Threat Monitor interface is treated specially: because the Threat Monitor
exists in TypeScript, communication must be language-agnostic (HTTP/JSON).
"""

from __future__ import annotations

import json
import logging
import urllib.request
from abc import abstractmethod
from typing import Any, Protocol, runtime_checkable

from io_gateway.models.exchange import Exchange
from io_gateway.models.health import HealthReport

logger = logging.getLogger(__name__)


@runtime_checkable
class EventBusInterface(Protocol):
    """
    The Event Bus carries signals across SAM.
    The IOGateway uses it to announce exchange events: not to think.

    Signal, do not reason.
    """

    @abstractmethod
    async def signal_exchange_event(
        self,
        event_type: str,
        exchange_id: str,
        domain: str,
        metadata: dict[str, Any],
    ) -> None: ...

    @abstractmethod
    async def signal_health_change(
        self,
        previous_status: str,
        current_status: str,
        report_summary: dict[str, Any],
    ) -> None: ...


@runtime_checkable
class HealthSupervisorInterface(Protocol):
    """
    The HealthSupervisor governs application lifecycle.
    The IOGateway observes lifecycle state and adjusts intake/output flow accordingly.
    """

    @abstractmethod
    def get_lifecycle_state(self) -> str:
        """Returns: 'initializing' | 'active' | 'suspended' | 'resuming' | 'shutdown'"""
        ...

    @abstractmethod
    def register_lifecycle_participant(self, participant: Any) -> None: ...


@runtime_checkable
class BrainInterface(Protocol):
    """
    The Brain understands. The IOGateway delivers.

    Incoming exchange payloads are forwarded to the Brain.
    The Brain issues output decisions; the IOGateway executes the exchange.
    Meaning is never extracted here.
    """

    @abstractmethod
    async def receive_intake(self, exchange: Exchange) -> None: ...


@runtime_checkable
class DigestiveSystemInterface(Protocol):
    """
    Informational intake resources are forwarded for digestion.
    Routing decision is made by the IOGatewayCore based on domain.
    Transformation of knowledge belongs to the Ingestion.
    """

    @abstractmethod
    async def receive_for_digestion(self, exchange: Exchange) -> None: ...


@runtime_checkable
class ResourceBusInterface(Protocol):
    """
    Exchange products enter application-wide circulation.
    The Resource Bus distributes; the IOGateway passes.
    """

    @abstractmethod
    async def circulate(self, exchange: Exchange) -> None: ...


@runtime_checkable
class EndocrineSystemInterface(Protocol):
    """
    The Regulation governs regulatory modes (alert, recovery, focus, etc.).
    The IOGateway reads current mode and adapts exchange intensity.

    A modifier of 1.0 means normal intake/output flow.
    < 1.0 means reduced rate (recovery mode).
    > 1.0 means elevated rate (alert mode).
    """

    @abstractmethod
    def get_regulatory_mode(self) -> str: ...

    @abstractmethod
    def get_io_throttle_modifier(self) -> float:
        """Returns float in range [0.1, 2.0]."""
        ...


@runtime_checkable
class ReflexEngineInterface(Protocol):
    """
    Urgent exchange failures that require immediate application attention
    are escalated through the Reflex Engine.
    The IOGateway does not generate reflexes: it notifies.
    """

    @abstractmethod
    async def report_critical_exchange_failure(
        self,
        domain: str,
        consecutive_failures: int,
        metadata: dict[str, Any],
    ) -> None: ...


@runtime_checkable
class MuscularySystemInterface(Protocol):
    """
    Outgoing exchanges that involve physical execution are coordinated
    with the Actuation.
    The IOGateway does not act: it carries the payload outward.
    """

    @abstractmethod
    async def prepare_output_execution(self, exchange: Exchange) -> bool:
        """Returns True when muscular system confirms output readiness."""
        ...


class ThreatMonitorGateway:
    """
    Language-agnostic gateway to the Threat Monitor (TypeScript).

    The Threat Monitor runs as an independent service over HTTP.
    The IOGateway reports anomalies and reads threat-monitor recommendations.
    It does not implement threat-monitor logic.

    If the Threat Monitor is unreachable, intake/output flow continues uninterrupted.
    """

    def __init__(self, base_url: str, timeout_seconds: float = 3.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_seconds

    async def report_exchange_anomaly(
        self,
        domain: str,
        anomaly_type: str,
        exchange_id: str,
        details: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Reports an anomalous exchange to the Threat Monitor.
        Returns an assessment dict or a fallback if unreachable.
        """
        payload = json.dumps({
            "domain": domain,
            "anomaly_type": anomaly_type,
            "exchange_id": exchange_id,
            "details": details,
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{self._base_url}/threat-monitor/exchange-anomaly",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                return json.loads(resp.read())
        except Exception as exc:
            logger.warning("Threat Monitor unreachable: %s: intake/output flow continues", exc)
            return {"status": "unreachable", "action": "none"}

    async def query_health_assessment(self, report: HealthReport) -> dict[str, Any]:
        """
        Submits a health report for threat-monitor review.
        The Threat Monitor may issue quarantine or escalation recommendations.
        """
        payload = json.dumps({
            "status": report.status.name,
            "failure_rate": report.metrics.failure_rate,
            "issues": report.issues,
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{self._base_url}/threat-monitor/health-assessment",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                return json.loads(resp.read())
        except Exception as exc:
            logger.warning("Threat monitor health query failed: %s", exc)
            return {"recommendation": "none"}
