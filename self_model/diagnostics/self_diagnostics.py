"""Self Diagnostics: make the Self Model's own awareness inspectable.

Diagnostics never change state; they only describe it, including
flagging internal inconsistencies (e.g. an unhealthy component with no
recorded limitation explaining why) so the Self Model's claims about
itself stay trustworthy and debuggable.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta

from self_model.core.types import utc_now
from self_model.limitation.limitation_registry import LimitationRegistry
from self_model.components.component_awareness_manager import ComponentAwarenessManager
from self_model.reflection.self_reflection_interface import SelfReflectionInterface
from self_model.state.state_awareness_engine import StateAwarenessEngine


@dataclass(frozen=True)
class DiagnosticsReport:
    generated_at: datetime
    unhealthy_component_ids: list[str]
    stale_component_ids: list[str]
    unexplained_unhealthy_component_ids: list[str]
    state_signal_count: int
    capability_count: int
    limitation_count: int
    component_count: int


class SelfDiagnostics:
    def __init__(
        self,
        reflection: SelfReflectionInterface,
        component_awareness_manager: ComponentAwarenessManager,
        limitation_registry: LimitationRegistry,
        state_awareness_engine: StateAwarenessEngine,
        stale_after: timedelta = timedelta(minutes=10),
    ) -> None:
        self._reflection = reflection
        self._components = component_awareness_manager
        self._limitations = limitation_registry
        self._state = state_awareness_engine
        self._stale_after = stale_after

    def run(self) -> DiagnosticsReport:
        report = self._reflection.full_self_report()
        now = utc_now()

        unhealthy_ids = [r.descriptor.component_id for r in self._components.get_unhealthy_components()]

        stale_ids = [
            r.descriptor.component_id
            for r in report.components
            if r.last_report_at is not None and (now - r.last_report_at) > self._stale_after
        ]

        explained_component_ids = {l.source_component for l in report.limitations}
        unexplained_ids = [oid for oid in unhealthy_ids if oid not in explained_component_ids]

        return DiagnosticsReport(
            generated_at=now,
            unhealthy_component_ids=unhealthy_ids,
            stale_component_ids=stale_ids,
            unexplained_unhealthy_component_ids=unexplained_ids,
            state_signal_count=len(self._state.get_history()),
            capability_count=len(report.capabilities),
            limitation_count=len(report.limitations),
            component_count=len(report.components),
        )

    def identity_report(self) -> str:
        identity = self._reflection.who_am_i()
        return (
            f"{identity.application_name} (application_id={identity.application_id}, "
            f"instance_id={identity.instance_id}, version={identity.version}, "
            f"boot_count={identity.boot_count})"
        )

    def component_map(self) -> dict[str, dict[str, str]]:
        return {
            r.descriptor.component_id: {
                "display_name": r.descriptor.display_name,
                "category": r.descriptor.category,
                "health": r.health.value,
                "status": r.status.value,
            }
            for r in self._components.list_components()
        }
