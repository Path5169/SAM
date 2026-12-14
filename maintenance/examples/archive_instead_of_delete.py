"""Scenario: Historical Reward Data -> Archive Coordinator -> Retention
Metadata Added -> Stored for Future Reference.
"""

from maintenance import MaintenanceCore, WasteCandidate, WasteCategory
from maintenance.policy_engine import ManualPolicy
from maintenance.types import CleanupTriggerType


class RewardHistoryAdapter:
    """Stand-in for the Reward's archive-side adapter."""

    def __init__(self):
        self._records = {"reward-42": b"resolved-reinforcement-record"}

    def component_name(self) -> str:
        return "reward"

    def scan_for_waste(self):
        return [
            WasteCandidate(
                candidate_id="reward-42",
                source_component="reward",
                category=WasteCategory.STALE_DIAGNOSTIC,
                description="reinforcement record no longer active",
                confidence=0.9,
            )
        ]

    def export_for_archive(self, candidate_id: str) -> bytes:
        return self._records[candidate_id]

    def confirm_archived(self, candidate_id: str) -> None:
        self._records.pop(candidate_id, None)


def main() -> None:
    core = MaintenanceCore()
    core.register_policy(ManualPolicy("manual"))
    adapter = RewardHistoryAdapter()
    core.register_waste_source(adapter)
    core.register_archivable_source(adapter)
    core.on_initialize()
    core.on_activate()

    core.run_cleanup_cycle(CleanupTriggerType.MANUAL)
    print("Archive statistics:", core.diagnostics_report().archive_statistics)


if __name__ == "__main__":
    main()
