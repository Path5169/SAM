"""tests/unit/autonomy/test_four_level_verification.py

Tests for the four-level verification framework and epistemic outcome claims.
"""
from __future__ import annotations

from autonomy.task_engine.models import (
    ExecutionOutcomeClaim,
    TaskRecord,
    VerificationEvidence,
    VerificationLevel,
)
from autonomy.task_engine.verifier import IndependentVerifier


def test_verification_level_never_overclaims() -> None:
    task = TaskRecord(objective="check status")
    # No evidence -> NONE / ATTEMPTED
    lvl0, clm0 = IndependentVerifier.compute_verification_level(False, [], task)
    assert lvl0 == VerificationLevel.NONE
    assert clm0 == ExecutionOutcomeClaim.ATTEMPTED

    # Step evidence only -> CONFIRMED / APPARENTLY_SUCCESSFUL (never VALIDATED)
    lvl2, clm2 = IndependentVerifier.compute_verification_level(
        True,
        [VerificationEvidence(check_name="step_evidence_evaluation", passed=True, detail="ok")],
        task,
    )
    assert lvl2 == VerificationLevel.CONFIRMED
    assert clm2 == ExecutionOutcomeClaim.APPARENTLY_SUCCESSFUL

    # File state check -> VALIDATED / INDEPENDENTLY_VERIFIED
    lvl3, clm3 = IndependentVerifier.compute_verification_level(
        True,
        [VerificationEvidence(check_name="file:out.txt", passed=True, detail="exists")],
        task,
    )
    assert lvl3 == VerificationLevel.VALIDATED
    assert clm3 == ExecutionOutcomeClaim.INDEPENDENTLY_VERIFIED

    # File state + command verification -> FULLY_VERIFIED / FULLY_VALIDATED
    lvl4, clm4 = IndependentVerifier.compute_verification_level(
        True,
        [
            VerificationEvidence(check_name="file:out.txt", passed=True, detail="exists"),
            VerificationEvidence(check_name="command:pytest -q", passed=True, detail="1 passed"),
        ],
        task,
    )
    assert lvl4 == VerificationLevel.FULLY_VERIFIED
    assert clm4 == ExecutionOutcomeClaim.FULLY_VALIDATED
