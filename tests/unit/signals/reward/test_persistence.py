import tempfile
from datetime import datetime, timezone

from signals.reward import (
    JSONFileRewardRepository,
    Provenance,
    RewardLevel,
    RewardSignal,
    SourceComponent,
)


def test_json_repository_round_trips_signal() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        repo = JSONFileRewardRepository(tmp_dir)

        provenance = Provenance(
            source_component=SourceComponent("muscular_system"),
            originating_event="completed scheduled actuation sequence without error",
            observed_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )
        signal = RewardSignal.new(
            category_key="execution",
            level=RewardLevel.HIGH,
            magnitude=0.7,
            confidence=0.85,
            pattern_key="execution:actuation",
            provenance=provenance,
        )

        repo.save_signal(signal)
        loaded = repo.load_signals()

        assert len(loaded) == 1
        round_tripped = loaded[0]
        assert round_tripped.id == signal.id
        assert round_tripped.category_key == signal.category_key
        assert round_tripped.pattern_key == signal.pattern_key
        assert round_tripped.level is RewardLevel.HIGH


def test_json_repository_round_trips_entries() -> None:
    from signals.reward import ReinforcementEntry

    with tempfile.TemporaryDirectory() as tmp_dir:
        repo = JSONFileRewardRepository(tmp_dir)
        entry = ReinforcementEntry(
            pattern_key="execution:actuation",
            category_key="execution",
            score=0.42,
            reinforcement_count=3,
            first_reinforced_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            last_reinforced_at=datetime(2026, 1, 2, tzinfo=timezone.utc),
            recent_signal_ids=(),
        )

        repo.save_entries([entry])
        loaded = repo.load_entries()

        assert len(loaded) == 1
        assert loaded[0].pattern_key == "execution:actuation"
        assert loaded[0].reinforcement_count == 3
