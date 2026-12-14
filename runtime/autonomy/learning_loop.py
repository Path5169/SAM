"""runtime/autonomy/learning_loop.py

Controlled, evidence-backed, reversible behavioral adaptation loop for SAM.

Observes accepted suggestions, dismissed notifications, poorly-timed interruptions,
and explicit workflow feedback. Applies bounded preference adaptations without ever
modifying core personality boundaries, permissions, or autonomy policies.
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from config.app_paths import data_root

logger = logging.getLogger("sam.runtime.learning_loop")

# Only these bounded preference keys may be adapted automatically.
APPROVED_ADAPTATION_KEYS = frozenset({
    "interruption_sensitivity",
    "preferred_verbosity",
    "preferred_task_granularity",
    "category_bias",
})

# Security/personality keys that can NEVER be modified by the learning loop.
FORBIDDEN_ADAPTATION_KEYS = frozenset({
    "autonomy_mode",
    "permission_engine",
    "personality_boundaries",
    "security_policy",
    "allow_email_send",
})


@dataclass
class FeedbackObservation:
    signal: str        # "suggestion_accepted" | "notification_dismissed" | "poorly_timed_interruption" | "proactive_useful" | "style_feedback"
    category: str
    evidence: str
    explicit: bool = False
    preferred_value: Any = None
    timestamp: float = field(default_factory=time.time)


@dataclass
class AdaptationRecord:
    id: str
    target_key: str
    old_value: Any
    new_value: Any
    evidence: str
    confidence: float
    applied: bool = True
    reverted: bool = False
    timestamp: float = field(default_factory=time.time)


class AdaptiveLearningLoop:
    """Bounded, explainable, and reversible preference adaptation manager."""

    def __init__(self, state_path: Path | None = None, proactive_engine: Any = None) -> None:
        base = data_root() / "data"
        base.mkdir(parents=True, exist_ok=True)
        self._state_path = state_path or (base / "adaptive_learning.json")
        self.proactive_engine = proactive_engine
        self._preferences: dict[str, Any] = {
            "interruption_sensitivity": 0.5,
            "preferred_verbosity": "balanced",
            "preferred_task_granularity": "standard",
        }
        self._observations: list[FeedbackObservation] = []
        self._adaptations: list[AdaptationRecord] = []
        self._load()

    def _load(self) -> None:
        if not self._state_path.exists():
            return
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                if isinstance(raw.get("preferences"), dict):
                    self._preferences.update(raw["preferences"])
                if isinstance(raw.get("adaptations"), list):
                    self._adaptations = [
                        AdaptationRecord(**item)
                        for item in raw["adaptations"]
                        if isinstance(item, dict) and "id" in item
                    ]
        except Exception as exc:
            logger.debug("Could not load adaptive learning state: %r", exc)

    def _save(self) -> None:
        try:
            payload = {
                "preferences": self._preferences,
                "adaptations": [asdict(a) for a in self._adaptations[-100:]],
                "updated_at": time.time(),
            }
            tmp = self._state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp.replace(self._state_path)
        except Exception as exc:
            logger.debug("Could not save adaptive learning state: %r", exc)

    def observe(self, obs: FeedbackObservation) -> AdaptationRecord | None:
        """Record feedback evidence and apply bounded adaptation if confidence is sufficient."""
        if not obs.evidence or not obs.evidence.strip():
            return None
        self._observations.append(obs)
        if len(self._observations) > 200:
            self._observations = self._observations[-200:]

        if obs.signal == "poorly_timed_interruption":
            old = float(self._preferences.get("interruption_sensitivity", 0.5))
            new = max(0.1, round(old - 0.1, 2))
            return self._apply_adaptation(
                "interruption_sensitivity", old, new,
                evidence=obs.evidence, confidence=0.8 if obs.explicit else 0.7,
            )

        if obs.signal == "notification_dismissed":
            if self.proactive_engine is not None and hasattr(self.proactive_engine, "record_feedback"):
                self.proactive_engine.record_feedback(obs.category, helpful=False)
            old = float(self._preferences.get("interruption_sensitivity", 0.5))
            new = max(0.1, round(old - 0.05, 2))
            return self._apply_adaptation(
                "interruption_sensitivity", old, new,
                evidence=obs.evidence, confidence=0.68,
            )

        if obs.signal in ("suggestion_accepted", "proactive_useful"):
            if self.proactive_engine is not None and hasattr(self.proactive_engine, "record_feedback"):
                self.proactive_engine.record_feedback(obs.category, helpful=True)
            old = float(self._preferences.get("interruption_sensitivity", 0.5))
            new = min(0.9, round(old + 0.05, 2))
            return self._apply_adaptation(
                "interruption_sensitivity", old, new,
                evidence=obs.evidence, confidence=0.75,
            )

        if obs.signal == "style_feedback" and obs.preferred_value in ("concise", "balanced", "detailed"):
            old = self._preferences.get("preferred_verbosity", "balanced")
            return self._apply_adaptation(
                "preferred_verbosity", old, obs.preferred_value,
                evidence=obs.evidence, confidence=0.95 if obs.explicit else 0.7,
            )

        return None

    def _apply_adaptation(
        self,
        target_key: str,
        old_value: Any,
        new_value: Any,
        *,
        evidence: str,
        confidence: float,
    ) -> AdaptationRecord | None:
        if target_key in FORBIDDEN_ADAPTATION_KEYS or target_key not in APPROVED_ADAPTATION_KEYS:
            logger.warning("Blocked unapproved adaptation target: %s", target_key)
            return None
        if confidence < 0.65:
            return None
        self._preferences[target_key] = new_value
        if target_key == "interruption_sensitivity" and self.proactive_engine is not None:
            self.proactive_engine.policy.interruption_sensitivity = float(new_value)
            if hasattr(self.proactive_engine, "_save"):
                self.proactive_engine._save()
        rec = AdaptationRecord(
            id=f"adp-{uuid.uuid4().hex[:10]}",
            target_key=target_key,
            old_value=old_value,
            new_value=new_value,
            evidence=evidence,
            confidence=confidence,
            applied=True,
            reverted=False,
        )
        self._adaptations.append(rec)
        self._save()
        return rec

    def revert_adaptation(self, adaptation_id: str) -> bool:
        """Revert a previously applied adaptation back to its prior value."""
        for rec in reversed(self._adaptations):
            if rec.id == adaptation_id and not rec.reverted:
                self._preferences[rec.target_key] = rec.old_value
                if rec.target_key == "interruption_sensitivity" and self.proactive_engine is not None:
                    self.proactive_engine.policy.interruption_sensitivity = float(rec.old_value)
                rec.reverted = True
                self._save()
                return True
        return False

    def preferences(self) -> dict[str, Any]:
        return dict(self._preferences)

    def history(self) -> list[dict[str, Any]]:
        return [asdict(a) for a in self._adaptations]
