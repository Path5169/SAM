from maintenance.lifecycle import MaintenanceLifecycle
from maintenance.types import LifecycleStage


def test_lifecycle_transitions():
    lifecycle = MaintenanceLifecycle()
    assert lifecycle.stage is LifecycleStage.DORMANT

    lifecycle.on_initialize()
    assert lifecycle.stage is LifecycleStage.INITIALIZING

    lifecycle.on_activate()
    assert lifecycle.is_active()

    lifecycle.on_suspend()
    assert lifecycle.stage is LifecycleStage.SUSPENDED
    assert not lifecycle.is_active()

    lifecycle.on_resume()
    assert lifecycle.is_active()

    lifecycle.on_shutdown()
    assert lifecycle.stage is LifecycleStage.SHUTTING_DOWN
