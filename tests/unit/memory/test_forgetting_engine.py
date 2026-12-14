from __future__ import annotations

import pytest

from memory.engines.forgetting_engine import ForgettingEngine
from memory.core.models import EpisodicTrace, MemoryStatus, SalienceLevel


def make_trace(
    salience: SalienceLevel = SalienceLevel.NORMAL,
    strength: float = 0.9,
    status: MemoryStatus = MemoryStatus.ACTIVE,
) -> EpisodicTrace:
    t = EpisodicTrace(content={})
    t.salience = salience
    t.strength = strength
    t.status = status
    return t


@pytest.fixture
def engine() -> ForgettingEngine:
    return ForgettingEngine()


def test_normal_decay_reduces_strength(engine: ForgettingEngine) -> None:
    trace = make_trace(strength=0.9)
    engine.apply_forgetting([trace], elapsed_days=1.0)
    assert trace.strength < 0.9


def test_critical_salience_decays_slower(engine: ForgettingEngine) -> None:
    normal = make_trace(salience=SalienceLevel.NORMAL, strength=0.9)
    critical = make_trace(salience=SalienceLevel.CRITICAL, strength=0.9)
    engine.apply_forgetting([normal, critical], elapsed_days=5.0)
    assert critical.strength > normal.strength


def test_low_salience_decays_faster(engine: ForgettingEngine) -> None:
    normal = make_trace(salience=SalienceLevel.NORMAL, strength=0.9)
    low = make_trace(salience=SalienceLevel.LOW, strength=0.9)
    engine.apply_forgetting([normal, low], elapsed_days=2.0)
    assert low.strength < normal.strength


def test_weak_memory_gets_archived(engine: ForgettingEngine) -> None:
    trace = make_trace(strength=0.3)
    trace.strength = 0.12  # just below ARCHIVE_THRESHOLD
    engine.apply_forgetting([trace], elapsed_days=0.0)
    assert trace.status == MemoryStatus.ARCHIVED


def test_very_weak_archived_memory_becomes_decayed(engine: ForgettingEngine) -> None:
    trace = make_trace(status=MemoryStatus.ARCHIVED)
    trace.strength = 0.06  # above REMOVE_THRESHOLD but archived decays faster
    # Run enough cycles
    for _ in range(10):
        engine.apply_forgetting([trace], elapsed_days=2.0)
        if trace.status == MemoryStatus.DECAYED:
            break
    assert trace.status == MemoryStatus.DECAYED


def test_decayed_memory_is_skipped(engine: ForgettingEngine) -> None:
    trace = make_trace(status=MemoryStatus.DECAYED, strength=0.5)
    engine.apply_forgetting([trace], elapsed_days=10.0)
    assert trace.strength == 0.5  # untouched


def test_report_counts_decayed(engine: ForgettingEngine) -> None:
    traces = [make_trace(strength=0.9) for _ in range(3)]
    report = engine.apply_forgetting(traces, elapsed_days=1.0)
    assert report.decayed_count == 3


def test_retention_policy_archives_overflow(engine: ForgettingEngine) -> None:
    traces = [make_trace(strength=0.9) for _ in range(15)]
    report = engine.apply_retention_policy(traces, max_memories=10)
    assert report.archived_count == 5
    archived = sum(1 for t in traces if t.status == MemoryStatus.ARCHIVED)
    assert archived == 5


def test_retention_policy_protects_high_salience(engine: ForgettingEngine) -> None:
    normal_traces = [make_trace(strength=0.5) for _ in range(8)]
    high_traces = [make_trace(salience=SalienceLevel.HIGH, strength=0.5) for _ in range(4)]
    all_traces = normal_traces + high_traces
    engine.apply_retention_policy(all_traces, max_memories=10)
    for t in high_traces:
        assert t.status == MemoryStatus.ACTIVE


def test_protect_raises_salience_critical(engine: ForgettingEngine) -> None:
    trace = make_trace(salience=SalienceLevel.NORMAL)
    engine.protect(trace, signal=0.95)
    assert trace.salience == SalienceLevel.CRITICAL


def test_protect_raises_salience_high(engine: ForgettingEngine) -> None:
    trace = make_trace(salience=SalienceLevel.NORMAL)
    engine.protect(trace, signal=0.75)
    assert trace.salience == SalienceLevel.HIGH


def test_last_reports(engine: ForgettingEngine) -> None:
    traces = [make_trace()]
    engine.apply_forgetting(traces, elapsed_days=1.0)
    engine.apply_forgetting(traces, elapsed_days=1.0)
    reports = engine.last_reports(5)
    assert len(reports) == 2


def test_last_applied_updated(engine: ForgettingEngine) -> None:
    assert engine.last_applied is None
    engine.apply_forgetting([], elapsed_days=1.0)
    assert engine.last_applied is not None
