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
from idle_cycle.exceptions import InvalidStateTransitionError, NoActiveSleepSessionError
from idle_cycle.states import SleepState, SleepStateManager


def test_initial_state_is_awake():
    mgr = SleepStateManager()
    assert mgr.current_state is SleepState.AWAKE
    assert mgr.active_session is None
    assert not mgr.is_asleep()


def test_legal_descent_sequence():
    mgr = SleepStateManager()
    mgr.transition_to(SleepState.DROWSY)
    mgr.transition_to(SleepState.LIGHT_SLEEP)
    mgr.transition_to(SleepState.DEEP_SLEEP)
    mgr.transition_to(SleepState.RECOVERY_SLEEP)
    assert mgr.current_state is SleepState.RECOVERY_SLEEP
    assert mgr.is_asleep()


def test_illegal_transition_raises():
    mgr = SleepStateManager()
    with pytest.raises(InvalidStateTransitionError):
        mgr.transition_to(SleepState.DEEP_SLEEP)


def test_light_sleep_cannot_go_directly_to_awake():
    mgr = SleepStateManager()
    mgr.transition_to(SleepState.DROWSY)
    mgr.transition_to(SleepState.LIGHT_SLEEP)
    with pytest.raises(InvalidStateTransitionError):
        mgr.transition_to(SleepState.AWAKE)


def test_session_created_on_descent_and_closed_on_wake():
    mgr = SleepStateManager()
    mgr.transition_to(SleepState.DROWSY)
    session = mgr.active_session
    assert session is not None
    mgr.transition_to(SleepState.LIGHT_SLEEP)
    mgr.transition_to(SleepState.WAKING)
    assert mgr.active_session is session  # still open until AWAKE
    mgr.transition_to(SleepState.AWAKE)
    assert mgr.active_session is None
    assert mgr.history == (session,)
    assert session.ended_at is not None


def test_forced_transition_only_targets_waking():
    mgr = SleepStateManager()
    mgr.transition_to(SleepState.DROWSY)
    with pytest.raises(InvalidStateTransitionError):
        mgr.transition_to(SleepState.DEEP_SLEEP, forced=True)


def test_forced_transition_marks_session_interrupted():
    mgr = SleepStateManager()
    mgr.transition_to(SleepState.DROWSY)
    mgr.transition_to(SleepState.LIGHT_SLEEP)
    mgr.transition_to(SleepState.WAKING, forced=True, reason="emergency")
    assert mgr.active_session.interrupted is True


@pytest.mark.parametrize("depth", [1, 2, 3])
def _test_forced_transition_allowed_from_any_sleep_depth_impl(depth):
    mgr = SleepStateManager()
    mgr.transition_to(SleepState.DROWSY)
    if depth >= 2:
        mgr.transition_to(SleepState.LIGHT_SLEEP)
    if depth >= 3:
        mgr.transition_to(SleepState.DEEP_SLEEP)
    mgr.transition_to(SleepState.WAKING, forced=True, reason="emergency")
    assert mgr.current_state is SleepState.WAKING


def test_forced_transition_allowed_from_sleep_depth_1():
    _test_forced_transition_allowed_from_any_sleep_depth_impl(1)


def test_forced_transition_allowed_from_sleep_depth_2():
    _test_forced_transition_allowed_from_any_sleep_depth_impl(2)


def test_forced_transition_allowed_from_sleep_depth_3():
    _test_forced_transition_allowed_from_any_sleep_depth_impl(3)


def test_require_active_session_raises_when_awake():
    mgr = SleepStateManager()
    with pytest.raises(NoActiveSleepSessionError):
        mgr.require_active_session()


def test_deepest_state_reached_tracks_correctly():
    mgr = SleepStateManager()
    mgr.transition_to(SleepState.DROWSY)
    mgr.transition_to(SleepState.LIGHT_SLEEP)
    mgr.transition_to(SleepState.DEEP_SLEEP)
    mgr.transition_to(SleepState.MAINTENANCE_SLEEP)
    session = mgr.active_session
    assert session.deepest_state_reached is SleepState.MAINTENANCE_SLEEP
