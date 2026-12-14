"""Access Control Engine: validates whether a source may invoke a capability,
given an externally-supplied trust evaluation.

The Security module validates access: it does not authenticate identities. Real
identity verification belongs to whatever component/system establishes the
`IdentityVerifier` contract defined in `interfaces.py`.
"""

from __future__ import annotations

from dataclasses import dataclass

from security.models import AccessDecision, AccessRequest, TrustLevel, trust_meets_minimum


@dataclass(slots=True)
class CapabilityPolicy:
    capability: str
    minimum_trust: TrustLevel
    description: str = ""


class AccessControlEngine:
    def __init__(self) -> None:
        self._policies: dict[str, CapabilityPolicy] = {}
        self._history: list[AccessDecision] = []

    def register_policy(self, policy: CapabilityPolicy) -> None:
        self._policies[policy.capability] = policy

    def policy_for(self, capability: str) -> CapabilityPolicy | None:
        return self._policies.get(capability)

    def evaluate(self, request: AccessRequest, evaluated_trust: TrustLevel) -> AccessDecision:
        policy = self._policies.get(request.capability)

        if policy is None:
            decision = AccessDecision(
                request_id=request.request_id,
                approved=False,
                reason=f"no access policy registered for capability '{request.capability}'",
                evaluated_trust=evaluated_trust,
                source_id=request.source_id,
            )
        elif not trust_meets_minimum(evaluated_trust, policy.minimum_trust):
            decision = AccessDecision(
                request_id=request.request_id,
                approved=False,
                reason=(
                    f"trust level '{evaluated_trust}' below required "
                    f"'{policy.minimum_trust}' for capability '{request.capability}'"
                ),
                evaluated_trust=evaluated_trust,
                source_id=request.source_id,
            )
        else:
            decision = AccessDecision(
                request_id=request.request_id,
                approved=True,
                reason=f"trust level '{evaluated_trust}' satisfies capability '{request.capability}'",
                evaluated_trust=evaluated_trust,
                source_id=request.source_id,
            )

        self._history.append(decision)
        return decision

    def history_for(self, source_id: str, limit: int = 50) -> list[AccessDecision]:
        matched = [d for d in self._history if d.source_id == source_id]
        return matched[-limit:]

    def all_history(self, limit: int = 100) -> list[AccessDecision]:
        return self._history[-limit:]
