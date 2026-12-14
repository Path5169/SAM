"""Scenario: Waste Accumulation Rising -> Hygiene Monitor -> Threshold
Exceeded -> Cleanup Recommended.
"""

from maintenance import MaintenanceCore


def main() -> None:
    core = MaintenanceCore()
    core.on_initialize()
    core.on_activate()

    for backlog_pressure in (0.1, 0.4, 0.7, 0.95):
        snapshot = core.score_hygiene(
            {"waste_backlog": backlog_pressure, "cleanup_backlog_age_hours": backlog_pressure}
        )
        print(
            f"backlog_pressure={backlog_pressure:.2f} -> "
            f"score={snapshot.score:.1f} risk={snapshot.risk_level.name}"
        )


if __name__ == "__main__":
    main()
