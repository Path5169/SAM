"""Python port of threat_monitor/monitoring/IntegrityMonitor.ts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .types import Observation, ObservationType

_CONSECUTIVE_FAILURE_ALARM = 3
_SILENCE_ALARM_MS = 30_000.0  # No observation for 30s is worth flagging.


@dataclass
class ComponentHealth:
    component_id: str
    component_name: str
    observation_count: int
    failure_count: int
    consecutive_failures: int
    last_observed_at: float
    anomaly_flags: list = field(default_factory=list)


class IntegrityMonitor:
    """Tracks per-component health indicators derived from observation
    history.

    Monitoring observes -- it does NOT repair or intervene. Anomaly
    flags are advisory signals for the detection and escalation
    layers.
    """

    def __init__(self) -> None:
        self._health: dict[str, ComponentHealth] = {}

    def observe(self, observation: Observation) -> None:
        component_id = observation.source.id
        prior = self._health.get(component_id) or self._seed(observation)

        failed = self._indicates_failure(observation)

        updated = ComponentHealth(
            component_id=prior.component_id,
            component_name=prior.component_name,
            observation_count=prior.observation_count + 1,
            failure_count=prior.failure_count + (1 if failed else 0),
            consecutive_failures=(prior.consecutive_failures + 1) if failed else 0,
            last_observed_at=observation.timestamp,
            anomaly_flags=self._recompute_flags(observation, prior, failed),
        )
        self._health[component_id] = updated

    def get_health(self, component_id: str) -> Optional[ComponentHealth]:
        return self._health.get(component_id)

    def get_all_health(self) -> list[ComponentHealth]:
        return list(self._health.values())

    def clear_anomaly_flags(self, component_id: str) -> None:
        h = self._health.get(component_id)
        if h is not None:
            h.anomaly_flags = []

    @staticmethod
    def _seed(observation: Observation) -> ComponentHealth:
        return ComponentHealth(
            component_id=observation.source.id,
            component_name=observation.source.name,
            observation_count=0,
            failure_count=0,
            consecutive_failures=0,
            last_observed_at=0.0,
            anomaly_flags=[],
        )

    @staticmethod
    def _indicates_failure(obs: Observation) -> bool:
        failure_count = obs.payload.get("failureCount")
        return (
            obs.payload.get("error") is True
            or obs.payload.get("failed") is True
            or (isinstance(failure_count, (int, float)) and not isinstance(failure_count, bool) and failure_count > 0)
        )

    @staticmethod
    def _recompute_flags(obs: Observation, prior: ComponentHealth, failed: bool) -> list:
        flags = set(prior.anomaly_flags)

        consecutive_after = (prior.consecutive_failures + 1) if failed else 0
        if consecutive_after >= _CONSECUTIVE_FAILURE_ALARM:
            flags.add("CONSECUTIVE_FAILURE_STREAK")
        else:
            flags.discard("CONSECUTIVE_FAILURE_STREAK")

        if obs.type == ObservationType.LIFECYCLE and obs.payload.get("unexpected") is True:
            flags.add("UNEXPECTED_LIFECYCLE_BEHAVIOR")

        if prior.last_observed_at > 0:
            gap = obs.timestamp - prior.last_observed_at
            if gap > _SILENCE_ALARM_MS:
                flags.add("PROLONGED_SILENCE")
            else:
                flags.discard("PROLONGED_SILENCE")

        return list(flags)
