"""Central coordinator of information transformation.

IngestionPipeline transforms; it does not interpret. It coordinates intake,
parsing, cleaning, extraction, chunking, and packaging, and gates all of it
behind lifecycle state and the current digestive intensity profile.
"""
from dataclasses import dataclass
from ..intake.intake_models import RawIntake, IntakeDomain
from ..intake.intake_registry import IntakeRegistry
from ..intake.intake_adapters import IntakeAdapter
from ..parsing.parsing_engine import ParsingEngine
from ..cleaning.cleaning_layer import CleaningLayer
from ..safety.integrity_layer import IntegrityValidator
from ..extraction.extraction_engine import NutrientExtractionEngine
from ..chunking.chunking_engine import ChunkingEngine
from ..packaging.nutrient_packaging import NutrientPackager, NutrientPackage
from ..waste.waste_management import WasteBin
from ..modulation.digestion_profile import DigestionProfile, DEFAULT_PROFILE, resolve_profile
from ..diagnostics.diagnostics import DigestionDiagnostics, DiagnosticsReport
from ..lifecycle.lifecycle import LifecycleParticipant, LifecycleState
from ..interfaces.ports import (
    EventBusPort, BrainKnowledgeConsumer, ThreatEscalationSink, ModulationSource,
)


@dataclass(frozen=True)
class IngestionResult:
    success: bool
    intake_identifier: str
    package: NutrientPackage | None = None
    rejection_reason: str | None = None


class IngestionPipeline:
    def __init__(self, event_bus_bus: EventBusPort | None = None,
                 brain_consumer: BrainKnowledgeConsumer | None = None,
                 threat_escalation_sink: ThreatEscalationSink | None = None,
                 modulation_source: ModulationSource | None = None,
                 max_content_chars: int = 2_000_000):
        self._intake_registry = IntakeRegistry()
        self._parsing_engine = ParsingEngine()
        self._cleaning_layer = CleaningLayer()
        self._integrity_validator = IntegrityValidator(max_content_chars=max_content_chars)
        self._extraction_engine = NutrientExtractionEngine()
        self._chunking_engine = ChunkingEngine()
        self._packager = NutrientPackager()
        self._waste_bin = WasteBin()
        self._diagnostics = DigestionDiagnostics(self._waste_bin)
        self._lifecycle = LifecycleParticipant()

        self._event_bus_bus = event_bus_bus
        self._brain_consumer = brain_consumer
        self._threat_escalation_sink = threat_escalation_sink
        self._modulation_source = modulation_source

        self._tick = 0

    # Lifecycle participation (HealthSupervisor-governed)
    def initialize(self) -> None:
        self._lifecycle.initialize()

    def activate(self) -> None:
        self._lifecycle.activate()

    def suspend(self) -> None:
        self._lifecycle.suspend()

    def resume(self) -> None:
        self._lifecycle.resume()

    def shutdown(self) -> None:
        self._lifecycle.shutdown()

    @property
    def lifecycle_state(self) -> LifecycleState:
        return self._lifecycle.state

    # Intake registration / submission
    def register_intake_adapter(self, domain: IntakeDomain, adapter: IntakeAdapter) -> None:
        self._intake_registry.register_adapter(domain, adapter)

    def submit_intake(self, domain: IntakeDomain, identifier: str, raw: object) -> None:
        self._intake_registry.submit(domain, identifier, raw, self._tick)

    def submit_raw_intake(self, raw_intake: RawIntake) -> None:
        self._intake_registry.submit_raw_intake(raw_intake)

    # Core transformation cycle
    def cycle(self) -> list[IngestionResult]:
        self._tick += 1
        if self._lifecycle.state != LifecycleState.ACTIVE:
            return []

        profile = self._current_profile()
        batch = self._intake_registry.drain(profile.max_intake_per_cycle)

        results = []
        for raw_intake in batch:
            if self._event_bus_bus is not None:
                self._event_bus_bus.notify_intake_received(raw_intake)
            results.append(self._digest_one(raw_intake, profile))
        return results

    def _digest_one(self, raw_intake: RawIntake, profile: DigestionProfile) -> IngestionResult:
        integrity = self._integrity_validator.validate(raw_intake)
        if not integrity.is_valid:
            self._reject(raw_intake, "integrity", integrity.reason)
            return IngestionResult(False, raw_intake.identifier, rejection_reason=integrity.reason)

        try:
            parsed = self._parsing_engine.parse(raw_intake.identifier, raw_intake.content, raw_intake.content_format)
            cleaned = self._cleaning_layer.clean(parsed)
            if not cleaned.segments:
                self._reject(raw_intake, "cleaning", "no_usable_segments_after_cleaning")
                return IngestionResult(False, raw_intake.identifier, rejection_reason="no_usable_segments_after_cleaning")

            nutrient_units = self._extraction_engine.extract(cleaned, profile.extractor_names())
            chunks = self._chunking_engine.chunk(
                raw_intake.identifier, cleaned.segments, nutrient_units, profile.chunk_target_chars
            )
            package = self._packager.package(
                domain=raw_intake.domain,
                identifier=raw_intake.identifier,
                tick=self._tick,
                chunks=chunks,
                nutrient_units=nutrient_units,
                provenance={
                    "content_format": raw_intake.content_format,
                    "extraction_depth": profile.extraction_depth.value,
                    "cleaning_report": cleaned.report,
                    "source_metadata": raw_intake.source_metadata,
                },
            )
        except Exception as exc:  # digestion must never crash the application
            self._reject(raw_intake, "transformation", f"unhandled_error:{type(exc).__name__}")
            self._diagnostics.record_failure(f"{raw_intake.identifier}: {exc}")
            return IngestionResult(False, raw_intake.identifier, rejection_reason="transformation_failure")

        self._diagnostics.record_intake(raw_intake.identifier, raw_intake.domain.value, self._tick, "digested")
        self._diagnostics.record_output(len(chunks), len(nutrient_units))

        if self._brain_consumer is not None:
            self._brain_consumer.receive_nutrient_package(package)
        if self._event_bus_bus is not None:
            self._event_bus_bus.propagate_output(package)

        return IngestionResult(True, raw_intake.identifier, package=package)

    def _reject(self, raw_intake: RawIntake, stage: str, reason: str) -> None:
        self._waste_bin.discard(raw_intake.identifier, stage, reason, self._tick, raw_intake.content)
        self._diagnostics.record_intake(raw_intake.identifier, raw_intake.domain.value, self._tick, "rejected")
        if self._threat_escalation_sink is not None and stage == "integrity":
            self._threat_escalation_sink.report_integrity_concern(raw_intake.identifier, reason)

    def _current_profile(self) -> DigestionProfile:
        if self._modulation_source is None:
            return DEFAULT_PROFILE
        return resolve_profile(
            mode=self._modulation_source.current_mode_name(),
            focus_modulation=self._modulation_source.current_focus_modulation(),
            caution_modulation=self._modulation_source.current_caution_modulation(),
        )

    # Diagnostics
    def diagnostics_report(self) -> DiagnosticsReport:
        return self._diagnostics.report()

    def waste_records(self) -> list:
        """Read-only view of rejected/failed intake records (WasteRecord
        objects from ingestion.waste.waste_management.WasteBin).
        Added so other components (Lymphatic) can honestly observe what
        Digestive has rejected, without reaching into the private
        _waste_bin attribute directly. Pure getter -- does not change
        digestion, rejection, or any existing behavior.
        """
        return self._waste_bin.records()
