"""Scenario: Idle Cycle Initiates Recovery -> Maintenance Cleanup Window
Opens -> Waste Removed -> Hygiene Score Improves.
"""

from maintenance import MaintenanceCore, WasteCandidate, WasteCategory
from maintenance.policy_engine import SleepTriggeredPolicy


class SleepSystemAdapter:
    """Stand-in for the Idle Cycle's window-open signal."""

    def __init__(self):
        self.window_open = False

    def is_cleanup_window_open(self) -> bool:
        return self.window_open


class StaleDiagnosticsSource:
    """Stand-in for a IO Gateway-side adapter."""

    def component_name(self) -> str:
        return "io_gateway"

    def scan_for_waste(self):
        return [
            WasteCandidate(
                candidate_id=f"diag-{i}",
                source_component="io_gateway",
                category=WasteCategory.TEMPORARY_ARTIFACT,
                description="expired exchange artifact",
                confidence=0.92,
            )
            for i in range(5)
        ]

    def remove_waste(self, candidate_id: str) -> bool:
        return True


def main() -> None:
    sleep = SleepSystemAdapter()
    core = MaintenanceCore(sleep_window_provider=sleep)
    core.register_policy(SleepTriggeredPolicy("deep_clean"))
    core.register_waste_source(StaleDiagnosticsSource())
    core.on_initialize()
    core.on_activate()

    before = core.score_hygiene({"waste_backlog": 0.8})
    print("Hygiene before sleep:", before.score, before.risk_level.name)

    sleep.window_open = True
    core.run_sleep_cleanup()

    after = core.score_hygiene({"waste_backlog": 0.1})
    print("Hygiene after sleep cleanup:", after.score, after.risk_level.name)


if __name__ == "__main__":
    main()
