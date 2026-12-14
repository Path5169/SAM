from datetime import timedelta

from signals.reward import DecayPolicy, RewardDecayEngine


def test_half_life_halves_value(decay_engine: RewardDecayEngine) -> None:
    policy = decay_engine.policy_for("execution")
    decayed = decay_engine.decay(1.0, policy.half_life, "execution")
    assert abs(decayed - 0.5) < 1e-9


def test_zero_elapsed_means_no_decay(decay_engine: RewardDecayEngine) -> None:
    decayed = decay_engine.decay(0.8, timedelta(0), "execution")
    assert decayed == 0.8


def test_floor_is_respected() -> None:
    engine = RewardDecayEngine(DecayPolicy(half_life=timedelta(days=1), floor=0.1))
    decayed = engine.decay(1.0, timedelta(days=100), "execution")
    assert decayed >= 0.1 - 1e-9


def test_category_override_differs_from_default() -> None:
    engine = RewardDecayEngine(
        default_policy=DecayPolicy(half_life=timedelta(days=14)),
        category_policies={"protection": DecayPolicy(half_life=timedelta(days=1))},
    )
    elapsed = timedelta(days=2)
    default_decayed = engine.decay(1.0, elapsed, "execution")
    override_decayed = engine.decay(1.0, elapsed, "protection")
    assert override_decayed < default_decayed
