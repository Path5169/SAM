import asyncio

from health_supervisor.core.health_supervisor import HealthSupervisor
from health_supervisor.health.health_monitor import HealthCheckResult


def test_health_supervision_is_gated_until_startup_complete():
    health_supervisor = HealthSupervisor(interval_seconds=0.01)
    health_supervisor.register_component("late_component")
    health_supervisor.register_health_probe(
        "late_component", lambda: HealthCheckResult(healthy=False, detail="not active yet")
    )

    async def run():
        await health_supervisor.activate()
        await asyncio.sleep(0.03)
        # Startup pulses must not turn an expected not-yet-active component into
        # an application degradation decision.
        assert health_supervisor.health_snapshot().degraded == []
        assert health_supervisor.health_snapshot().unresponsive == []
        assert not health_supervisor.supervision_armed

        health_supervisor.complete_startup()
        await health_supervisor.heartbeat_engine.beat_once()
        assert health_supervisor.health_snapshot().degraded == ["late_component"]
        await health_supervisor.shutdown()

    asyncio.run(run())


def test_complete_startup_is_idempotent():
    health_supervisor = HealthSupervisor()
    assert not health_supervisor.supervision_armed
    health_supervisor.complete_startup()
    health_supervisor.complete_startup()
    assert health_supervisor.supervision_armed
