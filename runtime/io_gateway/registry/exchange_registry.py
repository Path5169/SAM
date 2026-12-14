"""
ExchangeRegistry: maintains awareness of all supported exchange domains.

Tracks registered intake providers and output channels.
Validates exchange contracts (domain format, direction).
Supports future extension without modifying other components.

The IOGateway should support future exchange methods without redesign.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum, auto
from typing import Any

logger = logging.getLogger(__name__)

_DOMAIN_PATTERN = re.compile(r"^[a-z][a-z0-9]*(\.[a-z][a-z0-9]*)*$")


class ExchangeCapability(Enum):
    INTAKE = auto()
    OUTPUT = auto()
    BIDIRECTIONAL = auto()


@dataclass
class DomainRegistration:
    """
    A record describing one registered exchange domain.
    """

    domain: str
    capability: ExchangeCapability
    description: str
    registered_at: datetime = field(default_factory=(lambda: datetime.now(timezone.utc).replace(tzinfo=None)))
    active: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


class ExchangeRegistry:
    """
    Authoritative catalog of all exchange domains known to the IOGateway.

    Providers and channels self-register here on startup.
    The IOGatewayCore queries this registry to validate exchange routing.
    """

    def __init__(self) -> None:
        self._registrations: dict[str, DomainRegistration] = {}

    def register(
        self,
        domain: str,
        capability: ExchangeCapability,
        description: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self._validate_domain(domain)
        if domain in self._registrations:
            existing = self._registrations[domain]
            if existing.capability != capability:
                raise ValueError(
                    f"Domain '{domain}' already registered with capability "
                    f"'{existing.capability.name}': cannot re-register as "
                    f"'{capability.name}'."
                )
            logger.debug("Domain re-registered (no-op): %s", domain)
            return

        self._registrations[domain] = DomainRegistration(
            domain=domain,
            capability=capability,
            description=description,
            metadata=metadata or {},
        )
        logger.info(
            "Exchange domain registered: %s [%s]", domain, capability.name
        )

    def deactivate(self, domain: str) -> None:
        if reg := self._registrations.get(domain):
            reg.active = False
            logger.info("Exchange domain deactivated: %s", domain)

    def activate(self, domain: str) -> None:
        if reg := self._registrations.get(domain):
            reg.active = True
            logger.info("Exchange domain reactivated: %s", domain)

    # Queries

    def supports_intake(self, domain: str) -> bool:
        reg = self._registrations.get(domain)
        if reg is None or not reg.active:
            return False
        return reg.capability in (
            ExchangeCapability.INTAKE,
            ExchangeCapability.BIDIRECTIONAL,
        )

    def supports_output(self, domain: str) -> bool:
        reg = self._registrations.get(domain)
        if reg is None or not reg.active:
            return False
        return reg.capability in (
            ExchangeCapability.OUTPUT,
            ExchangeCapability.BIDIRECTIONAL,
        )

    def get(self, domain: str) -> DomainRegistration | None:
        return self._registrations.get(domain)

    def all_domains(self) -> list[DomainRegistration]:
        return list(self._registrations.values())

    def active_domains(self) -> list[DomainRegistration]:
        return [r for r in self._registrations.values() if r.active]

    def intake_domains(self) -> list[str]:
        return [
            r.domain
            for r in self._registrations.values()
            if r.active
            and r.capability in (ExchangeCapability.INTAKE, ExchangeCapability.BIDIRECTIONAL)
        ]

    def output_domains(self) -> list[str]:
        return [
            r.domain
            for r in self._registrations.values()
            if r.active
            and r.capability in (ExchangeCapability.OUTPUT, ExchangeCapability.BIDIRECTIONAL)
        ]

    # Validation

    def validate_exchange_domain(self, domain: str, direction: str) -> tuple[bool, str]:
        """
        Validates that a domain is registered for the given direction.
        direction: 'intake' | 'output'
        """
        self._validate_domain(domain)
        if direction == "intake" and not self.supports_intake(domain):
            return False, f"Domain '{domain}' is not registered for intake."
        if direction == "output" and not self.supports_output(domain):
            return False, f"Domain '{domain}' is not registered for output."
        return True, ""

    @staticmethod
    def _validate_domain(domain: str) -> None:
        if not _DOMAIN_PATTERN.match(domain):
            raise ValueError(
                f"Invalid domain format: '{domain}'. "
                "Must be lowercase dot-separated segments, e.g. 'network.api'."
            )
