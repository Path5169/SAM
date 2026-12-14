"""Python port of threat_monitor/detection/detectors/*.ts."""

from __future__ import annotations

from typing import Optional

from .self_registry import SelfRegistry
from .types import DetectionResult, Observation, ObservationType, LifecycleState

_FAILURE_THRESHOLD = 3


class BehaviorDetector:
    """Detects abnormal execution behaviors. Primarily observes
    Actuation execution signals. Does NOT interfere with
    execution -- observes only."""

    def detect(self, observation: Observation, self_registry: SelfRegistry) -> Optional[DetectionResult]:
        if observation.type not in (ObservationType.EXECUTION, ObservationType.BEHAVIOR):
            return None

        return (
            self._check_unknown_capability_invocation(observation, self_registry)
            or self._check_repeated_failures(observation)
        )

    @staticmethod
    def _check_unknown_capability_invocation(obs: Observation, self_registry: SelfRegistry) -> Optional[DetectionResult]:
        component_id = obs.payload.get("componentId")
        capability = obs.payload.get("capability")

        if not isinstance(component_id, str) or not isinstance(capability, str):
            return None

        if not self_registry.is_self(component_id):
            return None  # Handled by CommunicationDetector.

        if not self_registry.is_capability_known(component_id, capability):
            return DetectionResult(
                detected=True,
                pattern="UNKNOWN_CAPABILITY_INVOCATION",
                description=f'Component "{component_id}" invoked undeclared capability "{capability}".',
                evidence=[obs],
                raw_score=0.65,
            )
        return None

    @staticmethod
    def _check_repeated_failures(obs: Observation) -> Optional[DetectionResult]:
        failure_count = obs.payload.get("failureCount")
        if not isinstance(failure_count, (int, float)) or isinstance(failure_count, bool) or failure_count < _FAILURE_THRESHOLD:
            return None

        return DetectionResult(
            detected=True,
            pattern="REPEATED_EXECUTION_FAILURE",
            description=(
                f"Execution failure count ({failure_count}) exceeded threshold "
                f'({_FAILURE_THRESHOLD}) in "{obs.source.name}".'
            ),
            evidence=[obs],
            raw_score=min(1.0, failure_count / 10),
        )


class CommunicationDetector:
    """Detects invalid, unauthorized, or malformed communication
    patterns. Observes Event Bus signal traffic without becoming
    a signal layer itself."""

    def detect(self, observation: Observation, self_registry: SelfRegistry) -> Optional[DetectionResult]:
        if observation.type != ObservationType.COMMUNICATION:
            return None

        return (
            self._check_malformed_message(observation)
            or self._check_unrecognized_sender(observation, self_registry)
            or self._check_unexpected_interface(observation, self_registry)
        )

    @staticmethod
    def _check_malformed_message(obs: Observation) -> Optional[DetectionResult]:
        if obs.payload.get("malformed") is not True:
            return None
        sender = obs.payload.get("senderId", obs.source.id)
        receiver = obs.payload.get("receiverId", "unknown")
        return DetectionResult(
            detected=True,
            pattern="MALFORMED_COMMUNICATION",
            description=f'Malformed message from "{sender}" to "{receiver}".',
            evidence=[obs],
            raw_score=0.55,
        )

    @staticmethod
    def _check_unrecognized_sender(obs: Observation, self_registry: SelfRegistry) -> Optional[DetectionResult]:
        sender_id = obs.payload.get("senderId")
        sender_id = sender_id if isinstance(sender_id, str) else obs.source.id

        if self_registry.is_self(sender_id):
            return None

        return DetectionResult(
            detected=True,
            pattern="UNRECOGNIZED_SENDER",
            description=f'Communication from unregistered origin "{sender_id}".',
            evidence=[obs],
            raw_score=0.75,
        )

    @staticmethod
    def _check_unexpected_interface(obs: Observation, self_registry: SelfRegistry) -> Optional[DetectionResult]:
        sender_id = obs.payload.get("senderId")
        sender_id = sender_id if isinstance(sender_id, str) else obs.source.id
        interface_name = obs.payload.get("interfaceName")

        if not isinstance(interface_name, str) or not self_registry.is_self(sender_id):
            return None

        if not self_registry.is_interface_known(sender_id, interface_name):
            return DetectionResult(
                detected=True,
                pattern="UNEXPECTED_INTERFACE_USAGE",
                description=f'Component "{sender_id}" communicated over undeclared interface "{interface_name}".',
                evidence=[obs],
                raw_score=0.60,
            )
        return None


class IntegrityDetector:
    """Detects corruption and state consistency violations. Observes
    integrity signals raised by any component about itself. Does NOT
    repair. Observes and reports."""

    def detect(self, observation: Observation) -> Optional[DetectionResult]:
        if observation.type != ObservationType.INTEGRITY:
            return None

        return (
            self._check_corruption_flag(observation)
            or self._check_state_hash_mismatch(observation)
            or self._check_registration_inconsistency(observation)
        )

    @staticmethod
    def _check_corruption_flag(obs: Observation) -> Optional[DetectionResult]:
        if obs.payload.get("corrupted") is not True:
            return None
        return DetectionResult(
            detected=True,
            pattern="CORRUPTION_DETECTED",
            description=f'Corruption flag raised by component "{obs.source.name}".',
            evidence=[obs],
            raw_score=0.90,
        )

    @staticmethod
    def _check_state_hash_mismatch(obs: Observation) -> Optional[DetectionResult]:
        state_hash = obs.payload.get("stateHash")
        expected_hash = obs.payload.get("expectedHash")

        if not isinstance(state_hash, str) or not isinstance(expected_hash, str) or state_hash == expected_hash:
            return None

        return DetectionResult(
            detected=True,
            pattern="STATE_HASH_MISMATCH",
            description=(
                f'State hash mismatch in "{obs.source.name}": '
                f'expected "{expected_hash}", observed "{state_hash}".'
            ),
            evidence=[obs],
            raw_score=0.85,
        )

    @staticmethod
    def _check_registration_inconsistency(obs: Observation) -> Optional[DetectionResult]:
        if obs.payload.get("registrationMismatch") is not True:
            return None
        return DetectionResult(
            detected=True,
            pattern="REGISTRATION_INCONSISTENCY",
            description=f'Registration inconsistency reported by "{obs.source.name}".',
            evidence=[obs],
            raw_score=0.70,
        )


# Valid lifecycle transitions for any SAM component. Any transition not
# listed here is considered anomalous.
_VALID_TRANSITIONS: dict[str, list[str]] = {
    LifecycleState.UNINITIALIZED: [LifecycleState.INITIALIZING],
    LifecycleState.INITIALIZING: [LifecycleState.ACTIVE],
    LifecycleState.ACTIVE: [LifecycleState.SUSPENDED, LifecycleState.SHUTTING_DOWN],
    LifecycleState.SUSPENDED: [LifecycleState.RESUMING, LifecycleState.SHUTTING_DOWN],
    LifecycleState.RESUMING: [LifecycleState.ACTIVE],
    LifecycleState.SHUTTING_DOWN: [LifecycleState.TERMINATED],
    LifecycleState.TERMINATED: [],
}


class LifecycleDetector:
    """Detects unexpected or illegal lifecycle transitions. Observes
    Reflex Engine and component lifecycle signals. Does NOT generate
    reflexes or initiate transitions."""

    def detect(self, observation: Observation) -> Optional[DetectionResult]:
        if observation.type != ObservationType.LIFECYCLE:
            return None

        from_state = observation.payload.get("fromState")
        to_state = observation.payload.get("toState")

        if not isinstance(from_state, str) or not isinstance(to_state, str):
            return None

        allowed = _VALID_TRANSITIONS.get(from_state)

        if allowed is None:
            return DetectionResult(
                detected=True,
                pattern="UNKNOWN_LIFECYCLE_STATE",
                description=f'Component "{observation.source.name}" reported from unrecognized state "{from_state}".',
                evidence=[observation],
                raw_score=0.60,
            )

        if to_state not in allowed:
            return DetectionResult(
                detected=True,
                pattern="INVALID_LIFECYCLE_TRANSITION",
                description=(
                    f'Component "{observation.source.name}" made illegal transition: '
                    f'"{from_state}" -> "{to_state}".'
                ),
                evidence=[observation],
                raw_score=0.80,
            )

        return None
