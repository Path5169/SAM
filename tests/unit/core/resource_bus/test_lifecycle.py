from __future__ import annotations


import sys as _sys, os as _os
_dist_root = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..', '..'))
# components/resource_bus/ → import resource_bus as a package
if _dist_root not in _sys.path:
    _sys.path.insert(0, _dist_root)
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
from resource_bus.lifecycle.lifecycle_participant import LifecycleParticipant
from resource_bus.types import LifecycleState


def test_initial_state():
    lp = LifecycleParticipant()
    assert lp.state == LifecycleState.UNINITIALIZED
    assert not lp.is_operational()


def test_full_lifecycle():
    lp = LifecycleParticipant()
    lp.initialize()
    assert lp.state == LifecycleState.ACTIVE
    assert lp.is_operational()

    lp.suspend()
    assert lp.state == LifecycleState.SUSPENDED
    assert not lp.is_operational()

    lp.resume()
    assert lp.state == LifecycleState.ACTIVE

    lp.shutdown()
    assert lp.state == LifecycleState.TERMINATED
    assert not lp.is_operational()


def test_invalid_transition_raises():
    lp = LifecycleParticipant()
    with pytest.raises(RuntimeError):
        lp.suspend()  # Cannot suspend from UNINITIALIZED


def test_double_shutdown_is_idempotent():
    lp = LifecycleParticipant()
    lp.initialize()
    lp.shutdown()
    lp.shutdown()  # Must not raise
    assert lp.state == LifecycleState.TERMINATED


def test_resume_without_suspend_raises():
    lp = LifecycleParticipant()
    lp.initialize()
    with pytest.raises(RuntimeError):
        lp.resume()


def test_cannot_initialize_twice():
    lp = LifecycleParticipant()
    lp.initialize()
    with pytest.raises(RuntimeError):
        lp.initialize()
