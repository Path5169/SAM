"""application/composition/adapters/_base.py

``BaseComponentAdapter``: one implementation of the full
``component_registry.contracts.Component`` protocol (lifecycle, health,
registration, communication eligibility) that every concrete adapter
specialises declaratively.

Design rules (they matter because ``ComponentRegistry.birth()`` aborts the
WHOLE application if any ``on_*`` hook raises):

1. A lifecycle hook NEVER raises.  Failures are logged and remembered in
   ``last_error`` so ``health_check()`` reports DEGRADED instead of the
   application failing to boot.
2. ``health_check()`` NEVER raises and NEVER blocks on the persistent loop
   (it is called from the heartbeat, which runs on that loop).
3. Hooks are looked up by name on a *target* object (the wrapped instance, or
   something it owns such as ``instance.lifecycle``), so one table of names
   per adapter replaces hand-written boilerplate.
"""
from __future__ import annotations

import logging
from typing import Any, Iterable

from component_registry.contracts.health import HealthReport, HealthStatus
from component_registry.metadata.blueprint import ComponentBlueprint
from component_registry.metadata.identity import ComponentCategory, ComponentId
from component_registry.metadata.version import SemVer

from ._util import run_maybe_async

_log = logging.getLogger("sam.application.adapters")

_SEVERITY = {HealthStatus.HEALTHY: 0, HealthStatus.DEGRADED: 1, HealthStatus.UNHEALTHY: 2}


def state_to_status(state: Any) -> tuple[HealthStatus, str]:
    """Map any lifecycle-ish state (enum, str, bool) onto a HealthStatus."""
    if isinstance(state, bool):
        return (HealthStatus.HEALTHY, "active") if state else (HealthStatus.DEGRADED, "inactive")
    name = str(getattr(state, "value", getattr(state, "name", state))).lower()
    if "active" in name and "inactive" not in name:
        return HealthStatus.HEALTHY, name
    if any(k in name for k in ("shutdown", "shut_down", "shutting", "terminat", "failed", "error")):
        return HealthStatus.UNHEALTHY, name
    if any(k in name for k in ("suspend", "initializ", "dormant", "resum", "uninit", "inactive")):
        return HealthStatus.DEGRADED, name
    return HealthStatus.HEALTHY, name


def _is_benign(exc: BaseException) -> bool:
    text = str(exc).lower()
    return any(p in text for p in ("active to active", "already", "same state"))


class BaseComponentAdapter:
    """Concrete adapters override the class attributes below."""

    CATEGORY: ComponentCategory = ComponentCategory.CENTRAL
    VERSION: str = "1.0.0"
    SUMMARY: str = ""
    CAPABILITIES: Iterable[str] = ()

    # Names tried (first one that exists on the target is called).
    INIT_HOOKS: tuple[str, ...] = ()
    ACTIVATE_HOOKS: tuple[str, ...] = ()
    SLEEP_HOOKS: tuple[str, ...] = ()
    RECOVER_HOOKS: tuple[str, ...] = ()
    SHUTDOWN_HOOKS: tuple[str, ...] = ()

    LIFECYCLE_TIMEOUT: float = 60.0

    def __init__(self, component_id: str, instance: Any, **extras: Any) -> None:
        self._component_id = ComponentId(component_id)
        self.instance = instance
        self.extras = extras
        self.phase = "dormant"
        self.last_error: str | None = None
        self._blueprint = ComponentBlueprint(
            id=self._component_id,
            category=self.CATEGORY,
            version=SemVer.parse(self.VERSION),
            summary=self.SUMMARY or f"{component_id} component",
            capabilities=frozenset(self.CAPABILITIES),
        )

    # ---- RegistrationContract -------------------------------------------------
    @property
    def component_id(self) -> ComponentId:
        return self._component_id

    @property
    def blueprint(self) -> ComponentBlueprint:
        return self._blueprint

    def self_validate(self) -> list[str]:
        return ["wrapped instance is None"] if self.instance is None else []

    # ---- CommunicationEligibilityContract --------------------------------------
    def accepts_from(self, sender: ComponentId) -> bool:
        return True

    def permits_to(self, receiver: ComponentId) -> bool:
        return True

    # ---- lifecycle -------------------------------------------------------------
    def lifecycle_target(self) -> Any:
        """Object that owns the lifecycle verbs (override for e.g. ``.lifecycle``)."""
        return self.instance

    def _drive(self, phase: str, names: tuple[str, ...]) -> bool:
        target = self.lifecycle_target()
        for name in names:
            fn = getattr(target, name, None)
            if not callable(fn):
                continue
            try:
                run_maybe_async(fn, timeout=self.LIFECYCLE_TIMEOUT)
            except Exception as exc:  # noqa: BLE001 - hooks must never abort boot
                if _is_benign(exc):
                    _log.debug("%s.%s: benign %r", self._component_id, phase, exc)
                else:
                    self.last_error = f"{phase}: {exc!r}"
                    _log.warning("%s %s hook failed (non-fatal): %r", self._component_id, phase, exc)
            return True
        return False

    def _guard(self, phase: str, fn) -> None:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"{phase}: {exc!r}"
            _log.warning("%s %s failed (non-fatal): %r", self._component_id, phase, exc)

    def on_birth(self) -> None:
        self.phase = "born"

    def on_init(self) -> None:
        self._drive("init", self.INIT_HOOKS)
        self.phase = "initialized"

    def on_activate(self) -> None:
        self._drive("activate", self.ACTIVATE_HOOKS)
        self.phase = "active"

    def on_sleep(self) -> None:
        self._drive("sleep", self.SLEEP_HOOKS)
        self.phase = "sleeping"

    def on_recover(self) -> None:
        self._drive("recover", self.RECOVER_HOOKS)
        self.phase = "active"

    def on_shutdown(self) -> None:
        self._drive("shutdown", self.SHUTDOWN_HOOKS)
        self.phase = "terminated"

    # ---- HealthContract --------------------------------------------------------
    def probe(self) -> HealthReport | None:
        """Subclass hook: a fast, non-blocking, instance-specific report."""
        return None

    def health_check(self) -> HealthReport:
        try:
            if self.instance is None:
                return HealthReport(HealthStatus.UNHEALTHY, "wrapped instance is None")
            report = self.probe()
            if report is None:
                report = HealthReport(HealthStatus.HEALTHY, f"phase={self.phase}")
            if self.last_error and _SEVERITY[report.status] < 1:
                return HealthReport(HealthStatus.DEGRADED, f"{self.last_error}", dict(report.metrics))
            return report
        except Exception as exc:  # noqa: BLE001 - health is data, never an exception
            return HealthReport(HealthStatus.UNHEALTHY, f"health probe raised: {exc!r}")

    def state_report(self, state: Any, **metrics: float) -> HealthReport:
        status, detail = state_to_status(state)
        return HealthReport(status, f"{detail} (phase={self.phase})", {k: float(v) for k, v in metrics.items()})
