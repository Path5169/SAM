from maintenance.archive_coordinator import ArchiveCoordinator
from maintenance.cleanup_coordinator import CleanupCoordinator
from maintenance.diagnostics import HygieneDiagnostics
from maintenance.hygiene_monitor import HygieneMonitor
from maintenance.reclamation_manager import ResourceReclamationManager
from maintenance.types import CleanupTriggerType
from maintenance.waste_detection import WasteDetectionEngine

from .conftest import FakeWasteSource, make_candidate


def test_full_report_aggregates_all_sections():
    archive = ArchiveCoordinator()
    detection = WasteDetectionEngine()
    cleanup = CleanupCoordinator(detection, archive)
    monitor = HygieneMonitor()
    reclamation = ResourceReclamationManager()

    source = FakeWasteSource("brain", [make_candidate("a", confidence=0.95)])
    cleanup.register_removable_source(source)
    cleanup.run_cycle(CleanupTriggerType.MANUAL, [make_candidate("a", confidence=0.95)])
    monitor.score({"waste_backlog": 0.2})

    diagnostics = HygieneDiagnostics(cleanup, archive, monitor, reclamation)
    report = diagnostics.full_report()

    assert report.waste_report["total_processed"] == 1
    assert report.hygiene_trend
    assert "active_alerts" in report.cleanliness_summary
