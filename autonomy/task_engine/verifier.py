"""Independent four-level verification for TaskEngine outcomes."""
from __future__ import annotations

from .models import (
    ExecutionOutcomeClaim,
    TaskRecord,
    VerificationEvidence,
    VerificationLevel,
)


class IndependentVerifier:
    """Computes graduated verification levels from concrete evidence only."""

    @staticmethod
    def compute_verification_level(
        success: bool,
        evidence: list[VerificationEvidence],
        task: TaskRecord,
    ) -> tuple[VerificationLevel, ExecutionOutcomeClaim]:
        if not success or not evidence:
            return VerificationLevel.NONE, ExecutionOutcomeClaim.ATTEMPTED

        passed = [e for e in evidence if e.passed]
        if not passed:
            return VerificationLevel.NONE, ExecutionOutcomeClaim.ATTEMPTED

        has_file_or_state = any(
            e.check_name.startswith(("file:", "state:", "provider:")) for e in passed
        )
        has_command_or_test = any(
            e.check_name.startswith(("command:", "test:")) for e in passed
        )

        if has_file_or_state and has_command_or_test:
            return VerificationLevel.FULLY_VERIFIED, ExecutionOutcomeClaim.FULLY_VALIDATED
        if has_file_or_state:
            return VerificationLevel.VALIDATED, ExecutionOutcomeClaim.INDEPENDENTLY_VERIFIED
        return VerificationLevel.CONFIRMED, ExecutionOutcomeClaim.APPARENTLY_SUCCESSFUL
