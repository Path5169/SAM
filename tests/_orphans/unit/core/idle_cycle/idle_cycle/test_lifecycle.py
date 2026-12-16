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
from idle_cycle.lifecycle import LifecyclePhase, LifecycleTracker


def test_starts_uninitialized():
    tracker = LifecycleTracker()
    assert tracker.phase is LifecyclePhase.UNINITIALIZED
    assert tracker.is_active() is False


def test_normal_lifecycle_sequence():
    tracker = LifecycleTracker()
    tracker.initialize()
    assert tracker.phase is LifecyclePhase.INITIALIZED
    tracker.activate()
    assert tracker.is_active() is True
    tracker.suspend()
    assert tracker.phase is LifecyclePhase.SUSPENDED
    tracker.resume()
    assert tracker.is_active() is True
    tracker.shutdown()
    assert tracker.phase is LifecyclePhase.SHUT_DOWN


def test_cannot_activate_from_uninitialized():
    tracker = LifecycleTracker()
    with pytest.raises(ValueError):
        tracker.activate()


def test_cannot_suspend_when_not_active():
    tracker = LifecycleTracker()
    tracker.initialize()
    with pytest.raises(ValueError):
        tracker.suspend()


def test_cannot_resume_when_not_suspended():
    tracker = LifecycleTracker()
    tracker.initialize()
    tracker.activate()
    with pytest.raises(ValueError):
        tracker.resume()


def test_shutdown_is_always_allowed():
    tracker = LifecycleTracker()
    tracker.shutdown()
    assert tracker.phase is LifecyclePhase.SHUT_DOWN
