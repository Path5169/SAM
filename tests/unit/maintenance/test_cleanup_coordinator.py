from maintenance.archive_coordinator import ArchiveCoordinator
from maintenance.cleanup_coordinator import CleanupCoordinator
from maintenance.types import CleanupDisposition, CleanupTriggerType, WasteCategory
from maintenance.waste_detection import WasteDetectionEngine

from .conftest import FakeArchivableSource, FakeWasteSource, make_candidate


def build_coordinator():
    detection = WasteDetectionEngine()
    archive = ArchiveCoordinator()
    coordinator = CleanupCoordinator(detection, archive)
    return detection, archive, coordinator


def test_low_confidence_candidate_is_deferred():
    _, _, coordinator = build_coordinator()
    source = FakeWasteSource("brain", [make_candidate("a", confidence=0.1)])
    coordinator.register_removable_source(source)

    disposition = coordinator.decide_disposition(source.scan_for_waste()[0])

    assert disposition is CleanupDisposition.DEFER


def test_high_confidence_candidate_with_removable_source_is_removed():
    _, _, coordinator = build_coordinator()
    candidate = make_candidate("a", confidence=0.95, source_component="ingestion")
    source = FakeWasteSource("ingestion", [candidate])
    coordinator.register_removable_source(source)

    report = coordinator.run_cycle(CleanupTriggerType.MANUAL, [candidate])

    assert report.outcomes[0].succeeded
    assert "a" in source.removed


def test_archivable_category_is_archived_not_removed():
    _, archive, coordinator = build_coordinator()
    archivable_source = FakeArchivableSource("reward")
    archive.register_source(archivable_source)

    candidate = make_candidate(
        "r1", source_component="reward", category=WasteCategory.STALE_DIAGNOSTIC
    )
    removable_source = FakeWasteSource("reward", [candidate])
    coordinator.register_removable_source(removable_source)

    report = coordinator.run_cycle(CleanupTriggerType.MANUAL, [candidate])

    assert report.outcomes[0].succeeded
    assert report.outcomes[0].task.disposition is CleanupDisposition.ARCHIVE
    assert "r1" in archivable_source.confirmed


def test_unknown_source_defers_removal():
    _, _, coordinator = build_coordinator()
    candidate = make_candidate("a", confidence=0.95, source_component="unregistered_component")

    report = coordinator.run_cycle(CleanupTriggerType.MANUAL, [candidate])

    assert report.outcomes[0].task.disposition is CleanupDisposition.DEFER
