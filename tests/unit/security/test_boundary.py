from security.boundary import BoundaryManager
from security.exceptions import BoundaryViolationError
from security.models import (
    AccessRequest,
    BoundaryDirection,
    BoundaryEvent,
    BoundaryViolation,
    InteractionOutcome,
    SourceType,
)


def _inbound_request() -> AccessRequest:
    return AccessRequest(
        source_id="user-1",
        source_type=SourceType.USER,
        capability="ask_question",
        direction=BoundaryDirection.INBOUND,
    )


def test_validate_entry_accepts_matching_direction() -> None:
    boundary = BoundaryManager()
    boundary.validate_entry(_inbound_request())  # no raise


def test_validate_entry_rejects_outbound_request() -> None:
    boundary = BoundaryManager()
    outbound = AccessRequest(
        source_id="user-1",
        source_type=SourceType.USER,
        capability="ask_question",
        direction=BoundaryDirection.OUTBOUND,
    )
    try:
        boundary.validate_entry(outbound)
        assert False, "expected BoundaryViolationError"
    except BoundaryViolationError:
        pass


def test_denied_event_reduces_integrity_score() -> None:
    boundary = BoundaryManager()
    before = boundary.surface_integrity_check().integrity_score
    boundary.record_event(
        BoundaryEvent(
            direction=BoundaryDirection.INBOUND,
            outcome=InteractionOutcome.DENIED,
            source_id="user-1",
            detail="denied",
        )
    )
    after = boundary.surface_integrity_check()
    assert after.integrity_score < before
    assert after.violation_count == 1


def test_violation_severity_scales_penalty() -> None:
    boundary = BoundaryManager()
    boundary.record_violation(BoundaryViolation(source_id="user-1", severity=5, description="breach"))
    health = boundary.surface_integrity_check()
    assert health.integrity_score == 0.9  # 1.0 - 5 * 0.02


def test_recent_events_and_violations_are_capped() -> None:
    boundary = BoundaryManager()
    for i in range(5):
        boundary.record_event(
            BoundaryEvent(
                direction=BoundaryDirection.INBOUND,
                outcome=InteractionOutcome.APPROVED,
                source_id=f"user-{i}",
                detail="ok",
            )
        )
    assert len(boundary.recent_events(limit=2)) == 2
