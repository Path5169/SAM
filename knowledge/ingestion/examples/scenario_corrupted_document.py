"""Scenario: corrupted document.

Malformed input -> Integrity validation -> Waste management -> Diagnostics
updated -> Threat Monitor escalation -> processing continues safely for
subsequent valid intake.
"""
from ingestion import IngestionPipeline, IntakeDomain


class MockThreatEscalationSink:
    def report_integrity_concern(self, intake_identifier: str, reason: str) -> None:
        print(f"[Threat Monitor] escalation received: {intake_identifier} -> {reason}")


def run() -> None:
    core = IngestionPipeline(threat_escalation_sink=MockThreatEscalationSink())
    core.initialize()
    core.activate()

    corrupted = "binary garbage \x00\x00 follows"
    core.submit_intake(IntakeDomain.DOCUMENT, "doc:corrupted-1", corrupted)
    core.submit_intake(IntakeDomain.DOCUMENT, "doc:valid-1", "This is a perfectly normal document. It has real content.")

    results = core.cycle()
    for result in results:
        print(f"{result.intake_identifier}: success={result.success} reason={result.rejection_reason}")

    report = core.diagnostics_report()
    print(f"waste counts: {report.waste_counts_by_reason}")


if __name__ == "__main__":
    run()
