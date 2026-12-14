import pytest

from signals.incidents.lifecycle import PainSystemLifecycle
from signals.incidents.types import ApplicationLifecycleState


def test_initial_state_is_uninitialized():
    lifecycle = PainSystemLifecycle()
    assert lifecycle.state == ApplicationLifecycleState.UNINITIALIZED
    assert lifecycle.accepts_intake() is False


def test_normal_lifecycle_progression():
    lifecycle = PainSystemLifecycle()
    lifecycle.initialize()
    lifecycle.activate()
    assert lifecycle.state == ApplicationLifecycleState.ACTIVE
    assert lifecycle.accepts_intake() is True
    assert lifecycle.accepts_escalation() is True

    lifecycle.suspend()
    assert lifecycle.accepts_intake() is True
    assert lifecycle.accepts_escalation() is False

    lifecycle.resume()
    assert lifecycle.state == ApplicationLifecycleState.ACTIVE

    lifecycle.shutdown()
    assert lifecycle.accepts_intake() is False


def test_cannot_activate_from_uninitialized():
    lifecycle = PainSystemLifecycle()
    with pytest.raises(RuntimeError):
        lifecycle.activate()


def test_cannot_suspend_when_not_active():
    lifecycle = PainSystemLifecycle()
    lifecycle.initialize()
    with pytest.raises(RuntimeError):
        lifecycle.suspend()
