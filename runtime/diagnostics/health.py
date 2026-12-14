"""runtime.diagnostics.health: application health rollups for runtime's
own reports (Runtime Reports, Session Reports, Voice Reports, Chat
Reports, Health Reports -- the spec's Diagnostics requirement).

Built the same way application/composition/diagnostics.py builds its
own reports: read the live, real objects (here: application.adapters,
each with a real health_check()) rather than maintain a second,
separately-updated description of application state. component_registry.ComponentRegistry
has no single aggregate health call (see components/sam-component_registry/.../
component_registry.py's public methods -- topology()/validate() exist,
health_check_all() does not), so this module is exactly that
aggregation, done once, here -- not a redesign of anything sam-component_registry
or sam_application already provides.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os

from ..contracts.application import ApplicationCompositionLike

try:
    from component_registry.contracts.health import HealthStatus
except ImportError:  # pragma: no cover - only true outside the real application env
    HealthStatus = None  # type: ignore[assignment]


@dataclass(slots=True)
class ComponentHealthEntry:
    component_id: str
    status: str
    detail: str
    metrics: dict = field(default_factory=dict)


def application_health_summary(application: ApplicationCompositionLike) -> dict:
    """Return component health together with the active capability profile.

    SAM can boot in a deliberately restricted reliability-first profile.  The
    old summary exposed component counts but not the profile, which made a
    minimal runtime look equivalent to the fully wired development runtime.
    Keep this metadata observational: it does not enable or disable anything.
    """
    entries: list[ComponentHealthEntry] = []
    healthy = degraded = unhealthy = errored = 0

    minimal_core = os.environ.get("SAM_CORE_MINIMAL", "0").strip().lower() in {
        "1", "true", "yes", "on",
    }
    runtime_profile = "minimal" if minimal_core else "advanced"

    for component_id in sorted(application.adapters):
        adapter = application.adapters[component_id]
        try:
            report = adapter.health_check()
            status_value = getattr(report.status, "value", str(report.status))
            metrics = dict(getattr(report, "metrics", {}) or {})
            detail = report.detail
        except Exception as exc:  # health_check() is contractually not supposed to raise; report it as data anyway
            status_value = "unhealthy"
            detail = f"health_check() raised: {exc!r}"
            metrics = {}
            errored += 1

        if status_value == "healthy":
            healthy += 1
        elif status_value == "degraded":
            degraded += 1
        else:
            unhealthy += 1

        entries.append(ComponentHealthEntry(component_id=component_id, status=status_value, detail=detail, metrics=metrics))

    total = len(entries)
    overall = "healthy" if unhealthy == 0 and degraded == 0 else ("unhealthy" if unhealthy > 0 else "degraded")

    return {
        "overall_status": overall,
        "runtime_profile": runtime_profile,
        "capabilities": {
            "basic_tool_execution": True,
            "delegation": not minimal_core,
            "generated_tool_authoring": not minimal_core,
            "connector_facade": not minimal_core,
            "multi_phase_autonomy": not minimal_core,
        },
        "total_count": total,
        "healthy_count": healthy,
        "degraded_count": degraded,
        "unhealthy_count": unhealthy,
        "health_check_errors": errored,
        "components": [
            {"componentId": e.component_id, "status": e.status, "detail": e.detail, "metrics": e.metrics}
            for e in entries
        ],
    }
