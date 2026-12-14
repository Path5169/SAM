"""
Regulation policies: configuration objects for the ExchangeRegulator.

Policies are data, not logic. The Regulator applies them.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DomainPolicy:
    """
    Rate limiting policy for a specific exchange domain.
    """

    domain: str
    tokens_per_second: float
    burst_capacity: int
    timeout_seconds: float = 30.0
    max_payload_bytes: int = 10 * 1024 * 1024  # 10 MB default


@dataclass
class RegulationConfig:
    """
    Global regulation configuration.

    global_tokens_per_second: maximum combined exchange rate across all domains.
    domain_policies: per-domain overrides; domains without a policy use defaults.
    backoff_*: parameters for exponential backoff applied by the Recovery Coordinator.
    """

    global_tokens_per_second: float = 200.0
    global_burst_capacity: int = 400
    default_tokens_per_second: float = 50.0
    default_burst_capacity: int = 100
    default_timeout_seconds: float = 30.0
    default_max_payload_bytes: int = 10 * 1024 * 1024

    domain_policies: list[DomainPolicy] = field(default_factory=list)

    backoff_base_seconds: float = 1.0
    backoff_max_seconds: float = 60.0
    backoff_multiplier: float = 2.0

    def policy_for(self, domain: str) -> DomainPolicy:
        for p in self.domain_policies:
            if p.domain == domain or domain.startswith(p.domain + "."):
                return p
        return DomainPolicy(
            domain=domain,
            tokens_per_second=self.default_tokens_per_second,
            burst_capacity=self.default_burst_capacity,
            timeout_seconds=self.default_timeout_seconds,
            max_payload_bytes=self.default_max_payload_bytes,
        )
