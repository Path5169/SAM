import pytest

from self_model.core.types import ActivityState, HealthState, StateSignal
from self_model.state.state_awareness_engine import StateAwarenessEngine, UnknownStateDimensionError


def test_initial_state_is_unknown_on_both_axes() -> None:
    engine = StateAwarenessEngine()
    snapshot = engine.get_current_state()

    assert snapshot.activity == ActivityState.UNKNOWN
    assert snapshot.health == HealthState.UNKNOWN


def test_activity_and_health_axes_are_independent() -> None:
    engine = StateAwarenessEngine()

    engine.ingest_signal(StateSignal(source_component="idle_cycle", dimension="activity", value="sleeping"))
    engine.ingest_signal(StateSignal(source_component="threat_monitor", dimension="health", value="degraded"))

    snapshot = engine.get_current_state()
    assert snapshot.activity == ActivityState.SLEEPING
    assert snapshot.health == HealthState.DEGRADED
    assert snapshot.activity_source == "idle_cycle"
    assert snapshot.health_source == "threat_monitor"


def test_latest_signal_on_an_axis_wins() -> None:
    engine = StateAwarenessEngine()
    engine.ingest_signal(StateSignal(source_component="health_supervisor", dimension="activity", value="busy"))
    engine.ingest_signal(StateSignal(source_component="idle_cycle", dimension="activity", value="recovering"))

    assert engine.get_current_state().activity == ActivityState.RECOVERING


def test_unknown_dimension_raises() -> None:
    engine = StateAwarenessEngine()
    with pytest.raises(UnknownStateDimensionError):
        engine.ingest_signal(StateSignal(source_component="x", dimension="mood", value="awake"))


def test_unknown_value_for_known_dimension_raises() -> None:
    engine = StateAwarenessEngine()
    with pytest.raises(UnknownStateDimensionError):
        engine.ingest_signal(StateSignal(source_component="x", dimension="activity", value="ecstatic"))


def test_history_is_bounded_and_ordered() -> None:
    engine = StateAwarenessEngine(history_limit=2)
    engine.ingest_signal(StateSignal(source_component="a", dimension="activity", value="awake"))
    engine.ingest_signal(StateSignal(source_component="b", dimension="activity", value="busy"))
    engine.ingest_signal(StateSignal(source_component="c", dimension="activity", value="idle"))

    history = engine.get_history()

    assert len(history) == 2
    assert [s.source_component for s in history] == ["b", "c"]


def test_get_history_respects_limit_argument() -> None:
    engine = StateAwarenessEngine()
    for value in ("awake", "busy", "idle"):
        engine.ingest_signal(StateSignal(source_component="x", dimension="activity", value=value))

    assert len(engine.get_history(limit=1)) == 1
