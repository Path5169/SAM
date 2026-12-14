from security.exposure import ExposureManager
from security.lifecycle import SecurityLifecycleParticipant
from security.models import LifecycleState


def test_activate_exits_reduced_exposure() -> None:
    exposure = ExposureManager()
    lifecycle = SecurityLifecycleParticipant(exposure)
    exposure.enter_reduced_exposure()

    lifecycle.on_activate()

    assert lifecycle.state == LifecycleState.ACTIVE
    assert exposure.is_reduced is False


def test_suspend_enters_reduced_exposure() -> None:
    exposure = ExposureManager()
    lifecycle = SecurityLifecycleParticipant(exposure)
    lifecycle.on_activate()

    lifecycle.on_suspend()

    assert lifecycle.state == LifecycleState.SUSPENDED
    assert exposure.is_reduced is True


def test_sync_with_health_supervisor_mirrors_state() -> None:
    exposure = ExposureManager()
    lifecycle = SecurityLifecycleParticipant(exposure)

    lifecycle.sync_with_health_supervisor(LifecycleState.ACTIVE)
    assert lifecycle.state == LifecycleState.ACTIVE

    lifecycle.sync_with_health_supervisor(LifecycleState.SHUTTING_DOWN)
    assert lifecycle.state == LifecycleState.SHUTTING_DOWN
    assert exposure.is_reduced is True


def test_sleep_signal_reduces_exposure_without_changing_lifecycle_state() -> None:
    exposure = ExposureManager()
    lifecycle = SecurityLifecycleParticipant(exposure)
    lifecycle.on_activate()

    lifecycle.apply_sleep_state(is_recovering=True)

    assert lifecycle.state == LifecycleState.ACTIVE  # lifecycle state unchanged
    assert exposure.is_reduced is True

    lifecycle.apply_sleep_state(is_recovering=False)
    assert exposure.is_reduced is False
