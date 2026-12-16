from __future__ import annotations

try:
    import pytest
except ImportError:
    import os as _os, sys as _sys
    _here = _os.path.abspath(_os.path.dirname(__file__))
    _root = _here
    while _root != _os.path.dirname(_root):
        if _os.path.exists(_os.path.join(_root, "_pytest_compat.py")):
            break
        _root = _os.path.dirname(_root)
    if _root not in _sys.path:
        _sys.path.insert(0, _root)
    from _pytest_compat import pytest_stub as pytest  # type: ignore[assignment]
from idle_cycle.models import (
    MaintenanceTask,
    MaintenanceWindow,
    RecoveryDomain,
    RecoveryPlan,
    RecoveryTask,
)
from idle_cycle.quality import SleepQualityAnalyzer
from idle_cycle.states import SleepState, SleepStateManager


def make_completed_session():
    mgr = SleepStateManager()
    mgr.transition_to(SleepState.DROWSY)
    mgr.transition_to(SleepState.LIGHT_SLEEP)
    mgr.transition_to(SleepState.DEEP_SLEEP)
    mgr.transition_to(SleepState.RECOVERY_SLEEP)
    mgr.transition_to(SleepState.WAKING)
    return mgr.active_session


def test_full_completion_scores_high():
    session = make_completed_session()
    task = RecoveryTask(domain=RecoveryDomain.RESOURCE_RECOVERY, target_component="resource_bus", description="x")
    task.mark_complete()
    plan = RecoveryPlan(tasks=[task])

    mtask = MaintenanceTask(name="check", target_component="threat_monitor")
    mtask.mark_complete()
    window = MaintenanceWindow(tasks=[mtask])

    analyzer = SleepQualityAnalyzer()
    report = analyzer.score_session(
        session,
        recovery_plan=plan,
        maintenance_window=window,
        consolidation_session=None,
        pain_level_before=0.8,
        pain_level_after=0.1,
    )
    assert report.recovery_effectiveness == 1.0
    assert report.maintenance_completion == 1.0
    assert report.strain_reduction > 0.8
    assert report.interrupted is False
    assert report.overall_score > 0.8


def test_interrupted_session_halves_score():
    session = make_completed_session()
    session.interrupted = True
    analyzer = SleepQualityAnalyzer()
    report = analyzer.score_session(
        session,
        recovery_plan=None,
        maintenance_window=None,
        consolidation_session=None,
    )
    assert report.interrupted is True
    # recovery/resource/maintenance/strain default to 1.0, stability drops to 0.2
    # because the session was interrupted, then the whole average is halved.
    assert report.overall_score == pytest.approx(0.42, abs=0.01)


def test_partial_recovery_lowers_effectiveness():
    session = make_completed_session()
    done = RecoveryTask(domain=RecoveryDomain.RESOURCE_RECOVERY, target_component="resource_bus", description="x")
    done.mark_complete()
    pending = RecoveryTask(domain=RecoveryDomain.LOAD_REDUCTION, target_component="io_gateway", description="y")
    plan = RecoveryPlan(tasks=[done, pending])

    analyzer = SleepQualityAnalyzer()
    report = analyzer.score_session(
        session, recovery_plan=plan, maintenance_window=None, consolidation_session=None
    )
    assert report.recovery_effectiveness == 0.5


def test_no_pain_before_yields_full_strain_reduction():
    session = make_completed_session()
    analyzer = SleepQualityAnalyzer()
    report = analyzer.score_session(
        session,
        recovery_plan=None,
        maintenance_window=None,
        consolidation_session=None,
        pain_level_before=0.0,
        pain_level_after=0.0,
    )
    assert report.strain_reduction == 1.0


def test_trend_aggregates_recent_reports():
    session = make_completed_session()
    analyzer = SleepQualityAnalyzer()
    for _ in range(3):
        analyzer.score_session(session, recovery_plan=None, maintenance_window=None, consolidation_session=None)
    trend = analyzer.trend(last_n=2)
    assert trend["average_overall_score"] == 1.0
    assert trend["interrupted_ratio"] == 0.0
