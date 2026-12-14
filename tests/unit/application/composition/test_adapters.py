"""Unit tests for application.composition.adapters and RewardCore wiring."""
from __future__ import annotations

import threading
from types import SimpleNamespace

from application.composition import adapters as adapters_pkg
from application.composition.adapters._base import BaseComponentAdapter
from application.composition.adapters._util import run_maybe_async
from component_registry.contracts.health import HealthStatus
from signals.reward import (
    InMemoryRewardRepository,
    ReinforcementTracker,
    RewardAssessmentEngine,
    RewardCore,
    RewardDecayEngine,
    RewardGenerator,
)


class _RecordingCore:
    """Stand-in core supporting both sync and lifecycle hooks."""

    def __init__(self, *, fail_on: str | None = None) -> None:
        self.calls: list[str] = []
        self.fail_on = fail_on
        self.state = "dormant"

    def _hit(self, name: str) -> None:
        self.calls.append(name)
        if self.fail_on == name:
            raise RuntimeError(f"boom in {name}")
        self.state = "active" if name in ("activate", "on_activate", "resume", "on_resume", "start") else name

    def initialize(self) -> None: self._hit("initialize")
    def on_initialize(self) -> None: self._hit("on_initialize")
    def activate(self) -> None: self._hit("activate")
    def on_activate(self) -> None: self._hit("on_activate")
    def suspend(self) -> None: self._hit("suspend")
    def on_suspend(self) -> None: self._hit("on_suspend")
    def resume(self) -> None: self._hit("resume")
    def on_resume(self) -> None: self._hit("on_resume")
    def shutdown(self) -> None: self._hit("shutdown")
    def on_shutdown(self) -> None: self._hit("on_shutdown")
    def start(self) -> None: self._hit("start")
    def stop(self) -> None: self._hit("stop")
    def active_states(self) -> list: return []


def test_all_exported_adapters_instantiate_and_run_lifecycle():
    adapter_names = [
        name for name in adapters_pkg.__all__
        if name.endswith("Adapter") and name != "BaseComponentAdapter"
    ]
    assert len(adapter_names) == 23

    for idx, name in enumerate(adapter_names):
        cls = getattr(adapters_pkg, name)
        assert issubclass(cls, BaseComponentAdapter)
        core = _RecordingCore()
        # IncidentsAdapter & SecurityAdapter delegate lifecycle to core.lifecycle
        core.lifecycle = _RecordingCore()
        adapter = cls(f"comp_{idx}", core)

        adapter.on_birth()
        adapter.on_init()
        adapter.on_activate()
        adapter.on_sleep()
        adapter.on_recover()
        adapter.on_shutdown()
        report = adapter.health_check()
        assert report.status in (HealthStatus.HEALTHY, HealthStatus.DEGRADED, HealthStatus.UNHEALTHY)


def test_failing_core_degrades_instead_of_raising():
    core = _RecordingCore(fail_on="on_activate")
    adapter = adapters_pkg.ActuationAdapter("actuation", core)
    adapter.on_birth()
    adapter.on_init()
    adapter.on_activate()  # Must not raise!

    assert adapter.last_error is not None
    report = adapter.health_check()
    assert report.status in (HealthStatus.DEGRADED, HealthStatus.UNHEALTHY)


def test_incidents_and_security_activate_core_lifecycle():
    for cls, cid in (
        (adapters_pkg.IncidentsAdapter, "incidents"),
        (adapters_pkg.SecurityAdapter, "security"),
    ):
        lifecycle = _RecordingCore()
        core = SimpleNamespace(lifecycle=lifecycle, active_states=lambda: [])
        adapter = cls(cid, core)
        assert adapter.lifecycle_target() is lifecycle
        adapter.on_init()
        adapter.on_activate()
        assert len(lifecycle.calls) >= 2


def test_async_core_runs_on_sam_adapter_loop_thread():
    observed_threads: list[str] = []

    async def _coro() -> str:
        observed_threads.append(threading.current_thread().name)
        return "ok"

    result = run_maybe_async(_coro)
    assert result == "ok"
    assert observed_threads == ["sam-adapter-loop"]


def test_reward_core_public_attach_methods_deduplicate():
    assessment = RewardAssessmentEngine()
    decay = RewardDecayEngine()
    core = RewardCore(
        RewardGenerator(assessment),
        ReinforcementTracker(decay),
        decay,
        InMemoryRewardRepository(),
    )
    sink = object()
    prop = object()
    core.add_awareness_sink(sink)  # type: ignore[arg-type]
    core.add_awareness_sink(sink)  # type: ignore[arg-type]
    core.add_propagator(prop)  # type: ignore[arg-type]
    core.add_propagator(prop)  # type: ignore[arg-type]
    assert len(core._awareness_sinks) == 1
    assert len(core._propagators) == 1
