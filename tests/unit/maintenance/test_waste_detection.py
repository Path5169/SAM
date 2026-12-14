from maintenance.types import WastePriority
from maintenance.waste_detection import WasteDetectionEngine

from .conftest import FailingWasteSource, FakeWasteSource, make_candidate


def test_scan_all_aggregates_across_sources():
    engine = WasteDetectionEngine()
    engine.register_source(FakeWasteSource("brain", [make_candidate("a")]))
    engine.register_source(FakeWasteSource("ingestion", [make_candidate("b")]))

    results = engine.scan_all()

    assert {c.candidate_id for c in results} == {"a", "b"}


def test_scan_all_survives_a_failing_source():
    engine = WasteDetectionEngine()
    engine.register_source(FailingWasteSource())
    engine.register_source(FakeWasteSource("brain", [make_candidate("a")]))

    results = engine.scan_all()

    assert [c.candidate_id for c in results] == ["a"]


def test_prioritize_orders_by_priority_then_confidence():
    low = make_candidate("low", priority=WastePriority.LOW, confidence=0.9)
    high = make_candidate("high", priority=WastePriority.HIGH, confidence=0.5)

    ordered = WasteDetectionEngine.prioritize([low, high])

    assert [c.candidate_id for c in ordered] == ["high", "low"]


def test_unregister_source_stops_future_scans():
    engine = WasteDetectionEngine()
    engine.register_source(FakeWasteSource("brain", [make_candidate("a")]))
    engine.unregister_source("brain")

    assert engine.scan_all() == []
