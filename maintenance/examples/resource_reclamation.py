"""Scenario: Unused Cache Detected -> Verification -> Reclamation Manager
-> Resources Recovered.
"""

from datetime import timedelta

from maintenance import MaintenanceCore
from maintenance.types import ReclamationCandidate, utc_now


class CachePool:
    """Stand-in for a Ingestion-side cache adapter."""

    def __init__(self):
        self._idle = {
            "cache-7": ReclamationCandidate(
                candidate_id="rc-7",
                owner_name="cache_pool",
                resource_id="cache-7",
                description="unused transformation cache",
                idle_since=utc_now() - timedelta(minutes=20),
                estimated_size_bytes=4_194_304,
            )
        }

    def owner_name(self) -> str:
        return "cache_pool"

    def list_idle_resources(self):
        return list(self._idle.values())

    def release_resource(self, resource_id: str) -> bool:
        return self._idle.pop(resource_id, None) is not None


def main() -> None:
    core = MaintenanceCore()
    core.register_resource_owner(CachePool())
    core.on_initialize()
    core.on_activate()

    report = core.run_reclamation_cycle()
    print("Reclaimed bytes:", report.reclaimed_bytes)
    print("Outcomes:", [(o.candidate.resource_id, o.succeeded) for o in report.outcomes])


if __name__ == "__main__":
    main()
