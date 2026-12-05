import numpy as np
import pytest

from src.environment import MainLearningEnv
from src.environment.encoding import LESSON


def test_initial_mask_only_roots():
    env = MainLearningEnv()
    _, info = env.reset(seed=0)
    mask = info["action_mask"]
    assert mask.shape == (80,) and mask.dtype == bool
    unlocked = {a // 4 for a in np.flatnonzero(mask)}
    assert unlocked == set(env.curriculum.roots()) == {0}
    assert np.array_equal(mask, env.action_masks())


def test_mask_never_empty_and_consistent_with_prereqs():
    env = MainLearningEnv()
    rng = np.random.default_rng(0)
    for seed in range(10):
        _, info = env.reset(seed=seed)
        for _ in range(60):
            mask = info["action_mask"]
            assert mask.any()
            for k in range(20):
                ok = all(env.tracer.p[j] >= 0.6 for j in env.curriculum.prerequisites(k))
                assert mask[4 * k] == ok
            _, _, te, tr, info = env.step(int(rng.choice(np.flatnonzero(mask))))
            if te or tr:
                break


def test_configurable_threshold():
    env = MainLearningEnv(prereq_threshold=0.0)
    _, info = env.reset(seed=0)
    assert info["action_mask"].all()
    env = MainLearningEnv(prereq_threshold_overrides={1: 0.0})
    _, info = env.reset(seed=0)
    assert info["action_mask"][4] and not info["action_mask"][8]


def test_invalid_action_penalised_or_raised():
    env = MainLearningEnv()
    env.reset(seed=0)
    _, r, _, _, info = env.step(19 * 4 + LESSON)            # locked topic
    assert info["prereq_violation"] and not info["was_valid"]
    assert info["reward_components"]["prereq_violation"] == 1.0
    assert info["weighted_components"]["prereq_penalty"] == -env.cfg.reward.eta
    strict = MainLearningEnv(invalid_action_mode="raise")
    strict.reset(seed=0)
    with pytest.raises(ValueError):
        strict.step(19 * 4)
    with pytest.raises(ValueError):
        env.step(80)
