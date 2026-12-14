from __future__ import annotations

import pytest

from memory.engines.association_engine import AssociationEngine
from memory.engines.consolidation_engine import ConsolidationEngine
from memory.core.models import (
    EpisodicTrace,
    MemoryStatus,
    SalienceLevel,
)


@pytest.fixture
def engine() -> ConsolidationEngine:
    return ConsolidationEngine(AssociationEngine())


def make_trace(
    strength: float = 0.8,
    salience: SalienceLevel = SalienceLevel.NORMAL,
    access_count: int = 0,
    status: MemoryStatus = MemoryStatus.ACTIVE,
) -> EpisodicTrace:
    t = EpisodicTrace(content={}, tags={"test"}, salience=salience)
    t.strength = strength
    t.access_count = access_count
    t.status = status
    return t


def test_consolidate_eligible_strengthens(engine: ConsolidationEngine) -> None:
    trace = make_trace(strength=0.7)
    original = trace.strength
    report = engine.consolidate([trace])
    assert report.strengthened_count == 1
    assert trace.strength > original


def test_consolidate_marks_consolidated(engine: ConsolidationEngine) -> None:
    trace = make_trace(strength=0.7)
    engine.consolidate([trace])
    assert trace.status == MemoryStatus.CONSOLIDATED
    assert trace.last_consolidated is not None


def test_consolidate_skips_archived(engine: ConsolidationEngine) -> None:
    trace = make_trace(status=MemoryStatus.ARCHIVED)
    report = engine.consolidate([trace])
    assert report.consolidated_count == 0


def test_consolidate_skips_decayed(engine: ConsolidationEngine) -> None:
    trace = make_trace(status=MemoryStatus.DECAYED)
    report = engine.consolidate([trace])
    assert report.consolidated_count == 0


def test_eligible_by_salience_even_low_strength(engine: ConsolidationEngine) -> None:
    trace = make_trace(strength=0.1, salience=SalienceLevel.CRITICAL)
    report = engine.consolidate([trace])
    assert report.consolidated_count == 1


def test_eligible_by_access_count(engine: ConsolidationEngine) -> None:
    trace = make_trace(strength=0.1, access_count=5)
    report = engine.consolidate([trace])
    assert report.consolidated_count == 1


def test_strength_capped_at_one(engine: ConsolidationEngine) -> None:
    trace = make_trace(strength=0.99)
    engine.consolidate([trace])
    assert trace.strength <= 1.0


def test_sleep_consolidation_deeper_boost(engine: ConsolidationEngine) -> None:
    trace = make_trace(strength=0.4)
    before = trace.strength
    engine.sleep_consolidation([trace], depth=2.0)
    assert trace.strength > before


def test_sleep_consolidation_marks_consolidated(engine: ConsolidationEngine) -> None:
    trace = make_trace(strength=0.4)
    engine.sleep_consolidation([trace])
    assert trace.status == MemoryStatus.CONSOLIDATED


def test_reinforce_raises_strength(engine: ConsolidationEngine) -> None:
    trace = make_trace(strength=0.5)
    engine.reinforce(trace, reward_signal=0.5)
    assert trace.strength > 0.5
    assert trace.reward_signal == 0.5


def test_pain_encode_raises_salience(engine: ConsolidationEngine) -> None:
    trace = make_trace(salience=SalienceLevel.NORMAL)
    engine.pain_encode(trace, pain_signal=0.8)
    assert trace.salience == SalienceLevel.HIGH
    assert trace.pain_signal == 0.8


def test_last_reports_returns_history(engine: ConsolidationEngine) -> None:
    trace = make_trace(strength=0.7)
    engine.consolidate([trace])
    engine.consolidate([trace])
    reports = engine.last_reports(5)
    assert len(reports) == 2


def test_consolidation_backlog_count(engine: ConsolidationEngine) -> None:
    t1 = make_trace(strength=0.7, access_count=3)
    t1.last_consolidated = None
    t2 = make_trace(strength=0.1)
    backlog = engine.consolidation_backlog([t1, t2])
    assert backlog == 1
