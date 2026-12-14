"""
ExchangeRegulator: maintains healthy exchange patterns.

Applies token-bucket rate limiting at both the global and per-domain level.
Enforces payload size limits and timeout policies.
Adapts to endocrine regulatory mode when an EndocrineSystem is attached.

The IOGateway processes steadily. It does not gasp uncontrollably.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

from io_gateway.regulation.policies import RegulationConfig

if TYPE_CHECKING:
    from io_gateway.interfaces.component_interfaces import EndocrineSystemInterface

logger = logging.getLogger(__name__)


class _TokenBucket:
    """
    Classic token-bucket algorithm for rate limiting.

    Tokens refill at `rate` per second up to `capacity`.
    Each exchange consumes one token; if none are available, the exchange
    is denied.
    """

    __slots__ = ("_rate", "_capacity", "_tokens", "_last_refill")

    def __init__(self, rate: float, capacity: int) -> None:
        self._rate = rate
        self._capacity = float(capacity)
        self._tokens = float(capacity)
        self._last_refill = time.monotonic()

    def consume(self, tokens: float = 1.0) -> bool:
        self._refill()
        if self._tokens >= tokens:
            self._tokens -= tokens
            return True
        return False

    def _refill(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last_refill
        self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
        self._last_refill = now

    def adjust_rate(self, modifier: float) -> None:
        """Scale the refill rate by a modifier (e.g. from the Regulation)."""
        self._rate = max(0.1, self._rate * modifier)


class ExchangeRegulator:
    """
    Applies rate limits and payload constraints to intake and output exchanges.

    Supports per-domain and global token buckets.
    Respects endocrine regulatory mode when attached.
    """

    def __init__(self, config: RegulationConfig) -> None:
        self._config = config
        self._global_bucket = _TokenBucket(
            config.global_tokens_per_second,
            config.global_burst_capacity,
        )
        self._domain_buckets: dict[str, _TokenBucket] = {}
        self._endocrine: EndocrineSystemInterface | None = None
        self._last_endocrine_modifier: float = 1.0

    def attach_endocrine(self, endocrine: EndocrineSystemInterface) -> None:
        self._endocrine = endocrine

    # Public permit API

    async def permit_intake(self, domain: str) -> tuple[bool, str]:
        """
        Returns (True, "") when intake is permitted.
        Returns (False, reason) when denied.
        """
        self._sync_endocrine_modifier()
        return self._check(domain, "intake")

    async def permit_output(self, domain: str) -> tuple[bool, str]:
        return self._check(domain, "output")

    def validate_payload_size(self, domain: str, size_bytes: int) -> tuple[bool, str]:
        policy = self._config.policy_for(domain)
        if size_bytes > policy.max_payload_bytes:
            return False, (
                f"Payload {size_bytes}B exceeds domain limit "
                f"{policy.max_payload_bytes}B for '{domain}'."
            )
        return True, ""

    # Internal

    def _check(self, domain: str, direction: str) -> tuple[bool, str]:
        if not self._global_bucket.consume():
            logger.debug("Global rate limit exceeded (%s, %s).", domain, direction)
            return False, "global rate limit exceeded"

        bucket = self._get_domain_bucket(domain)
        if not bucket.consume():
            logger.debug("Domain rate limit exceeded: %s (%s).", domain, direction)
            return False, f"domain rate limit exceeded: {domain}"

        return True, ""

    def _get_domain_bucket(self, domain: str) -> _TokenBucket:
        if domain not in self._domain_buckets:
            policy = self._config.policy_for(domain)
            self._domain_buckets[domain] = _TokenBucket(
                policy.tokens_per_second,
                policy.burst_capacity,
            )
        return self._domain_buckets[domain]

    def _sync_endocrine_modifier(self) -> None:
        if self._endocrine is None:
            return
        modifier = self._endocrine.get_io_throttle_modifier()
        # Only adjust if modifier has changed meaningfully (> 1% drift).
        if abs(modifier - self._last_endocrine_modifier) > 0.01:
            ratio = modifier / self._last_endocrine_modifier
            self._global_bucket.adjust_rate(ratio)
            for bucket in self._domain_buckets.values():
                bucket.adjust_rate(ratio)
            self._last_endocrine_modifier = modifier
            logger.debug("Endocrine modifier applied: %.2f", modifier)
