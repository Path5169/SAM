"""Contracts between the ingestion pipeline and the rest of SAM.

These are interfaces only. Implementations belong to the respective
components. The ingestion pipeline depends on these abstractions and never
imports a concrete component class directly.
"""
from typing import Protocol
from ..intake.intake_models import RawIntake
from ..packaging.nutrient_packaging import NutrientPackage


class EventBusPort(Protocol):
    """Expected from the Event Bus: notification that intake has been
    received and propagation of finished output. The ingestion pipeline
    publishes through this; it does not implement transport and does not
    become a second communication layer."""

    def notify_intake_received(self, raw_intake: RawIntake) -> None: ...

    def propagate_output(self, package: NutrientPackage) -> None: ...


class BrainKnowledgeConsumer(Protocol):
    """Expected on the Brain side: a place to receive knowledge-ready
    structures. The ingestion pipeline never determines what a package
    means; the Brain decides that."""

    def receive_nutrient_package(self, package: NutrientPackage) -> None: ...


class ThreatEscalationSink(Protocol):
    """Expected on the Threat Monitor side: a place to escalate integrity
    concerns found during intake. The ingestion pipeline protects digestion
    itself; application-wide threat response remains the Threat Monitor's
    responsibility."""

    def report_integrity_concern(self, intake_identifier: str, reason: str) -> None: ...


class ModulationSource(Protocol):
    """Expected from the Regulation: the current modulation state,
    used to adjust digestive intensity (throughput and extraction depth).
    The ingestion pipeline reads this; it never regulates application-wide
    behavior itself."""

    def current_mode_name(self) -> str: ...

    def current_focus_modulation(self) -> float: ...

    def current_caution_modulation(self) -> float: ...


class SensoryExperienceSource(Protocol):
    """Documents the expected shape of future Perception intake. Not
    wired into IngestionPipeline -- the Perception does not provide intake
    yet. Defined here so its eventual integration requires no redesign of
    this package."""

    def pending_observations(self) -> list[dict]: ...


class ExecutionOutcomeSource(Protocol):
    """Documents the expected shape of future Actuation intake
    (execution histories). Not wired into IngestionPipeline for the same
    reason as SensoryExperienceSource."""

    def pending_execution_outcomes(self) -> list[dict]: ...
