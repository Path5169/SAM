"""Scenario: Inactive Session -> Waste Detection -> Cleanup Coordinator ->
Safe Removal -> Diagnostics Updated.
"""

from maintenance import MaintenanceCore, WasteCandidate, WasteCategory
from maintenance.policy_engine import ManualPolicy
from maintenance.types import CleanupTriggerType


class SessionStore:
    """Stand-in for a Resource Bus-side session adapter."""

    def __init__(self):
        self._sessions = {
            "sess-1": WasteCandidate(
                candidate_id="sess-1",
                source_component="resource_bus",
                category=WasteCategory.EXPIRED_SESSION,
                description="session inactive for 48h",
                confidence=0.97,
            )
        }

    def component_name(self) -> str:
        return "resource_bus"

    def scan_for_waste(self):
        return list(self._sessions.values())

    def remove_waste(self, candidate_id: str) -> bool:
        return self._sessions.pop(candidate_id, None) is not None


def main() -> None:
    core = MaintenanceCore()
    core.register_policy(ManualPolicy("manual"))
    core.register_waste_source(SessionStore())
    core.on_initialize()
    core.on_activate()

    report = core.run_cleanup_cycle(CleanupTriggerType.MANUAL)
    print("Outcomes:", [(o.task.candidate.candidate_id, o.succeeded) for o in report.outcomes])
    print("Diagnostics:", core.diagnostics_report().waste_report)


if __name__ == "__main__":
    main()
