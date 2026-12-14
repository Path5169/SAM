from datetime import datetime, timedelta, timezone

from signals.reward import (
    Provenance,
    ReinforcementTracker,
    RewardLevel,
    RewardSignal,
    SourceComponent,
)


def _signal(
    pattern_key: str,
    *,
    magnitude: float = 0.5,
    confidence: float = 0.8,
    category_key: str = "execution",
    created_at: datetime | None = None,
) -> RewardSignal:
    moment = created_at or datetime(2026, 1, 1, tzinfo=timezone.utc)
    provenance = Provenance(
        source_component=SourceComponent("muscular_system"),
        originating_event="test event",
        observed_at=moment,
    )
    return RewardSignal.new(
        category_key=category_key,
        level=RewardLevel.MODERATE,
        magnitude=magnitude,
        confidence=confidence,
        pattern_key=pattern_key,
        provenance=provenance,
        created_at=moment,
    )


def test_reinforce_creates_entry(tracker: ReinforcementTracker) -> None:
    entry = tracker.reinforce(_signal("pattern:a"))
    assert entry.pattern_key == "pattern:a"
    assert entry.reinforcement_count == 1
    assert entry.score > 0.0


def test_repeated_reinforcement_saturates(tracker: ReinforcementTracker) -> None:
    base_time = datetime(2026, 1, 1, tzinfo=timezone.utc)
    increments = []
    previous_score = 0.0
    for i in range(20):
        signal = _signal(
            "pattern:b",
            magnitude=0.9,
            confidence=0.9,
            created_at=base_time + timedelta(seconds=i),
        )
        entry = tracker.reinforce(signal)
        increments.append(entry.score - previous_score)
        previous_score = entry.score

    assert entry.score <= 1.0 + 1e-9
    # diminishing returns: later increments must not exceed earlier ones
    assert increments[-1] <= increments[0] + 1e-9


def test_top_patterns_orders_by_strength_descending(tracker: ReinforcementTracker) -> None:
    base_time = datetime(2026, 1, 1, tzinfo=timezone.utc)
    tracker.reinforce(_signal("pattern:weak", magnitude=0.1, confidence=0.5, created_at=base_time))
    tracker.reinforce(_signal("pattern:strong", magnitude=0.9, confidence=0.9, created_at=base_time))

    ranked = tracker.top_patterns(at=base_time)
    keys_in_order = [key for key, _ in ranked]
    assert keys_in_order.index("pattern:strong") < keys_in_order.index("pattern:weak")
