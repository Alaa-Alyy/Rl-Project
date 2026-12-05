import numpy as np
import pytest

from src.environment import MainLearningEnv, RewardWeights
from src.environment.reward import RewardComponents, total_reward, weighted_components, challenge_violation
from src.environment.encoding import EASY, HARD, LESSON
from src.environment.student_model import HiddenAssessment
from experiments.probe_policies import POLICIES, HACKING_PROBES, run_episode


def test_reward_formula():
    c = RewardComponents(0.1, 1.0, 0.5, 1.0, 1.0)
    w = RewardWeights(alpha=10, beta=2, lam=0.4, delta=0.5, eta=3)
    assert np.isclose(total_reward(c, w), 10 * 0.1 + 2 - 0.4 * 0.5 - 0.5 - 3)
    assert np.isclose(sum(weighted_components(c, w).values()), total_reward(c, w))
    assert challenge_violation(0.3) == 1 and challenge_violation(0.9) == 1
    assert challenge_violation(0.6) == 0 and challenge_violation(None) == 0


def test_decomposition_sums_to_reward_in_env():
    env = MainLearningEnv()
    _, info = env.reset(seed=0)
    rng = np.random.default_rng(1)
    for _ in range(60):
        _, r, te, tr, info = env.step(int(rng.integers(80)))
        assert np.isclose(sum(info["weighted_components"].values()), r)
        if te or tr:
            break


def test_hidden_assessment_independent_of_practice_answer():
    """Reward's mastery term must not depend on whether the practice answer was right."""
    env = MainLearningEnv(profile="average")
    env.reset(seed=0)
    for _ in range(4):
        env.step(LESSON)
    state = (env.student.mastery.copy(), env.assessed.copy())
    deltas = {}
    for forced in (True, False):
        env.student.mastery[:], env.assessed[:] = state[0], state[1]

        class Forced:                 # rng whose first draw decides the answer, then learn draw = no learning
            def __init__(self):
                self.calls = 0
            def random(self):
                self.calls += 1
                return 0.0 if (self.calls == 1 and forced) else 0.999999
            def normal(self, *a):
                return 0.0
        env._rng_dyn = Forced()
        _, _, _, _, info = env.step(EASY)
        assert info["correct"] is forced
        deltas[forced] = info["reward_components"]["delta_mastery"]
    assert deltas[True] == deltas[False]


def test_sampled_assessment_near_midrange():
    a = HiddenAssessment("sampled", 10, np.random.default_rng(0))
    m = np.full(20, 0.4)
    est = np.mean([a.assess(m).mean() for _ in range(2000)])
    assert abs(est - 0.4) < 0.01


def test_sampled_assessment_noise_cannot_pay_mastery_bonus():
    env = MainLearningEnv(
        profile={"initial_mastery": 0.6, "learn_rate": 0, "randomize": False},
        assessment_mode="sampled",
    )
    env.reset(seed=0)
    _, _, _, _, info = env.step(LESSON)
    assert info["hidden"]["assessed_mastery"].max() >= env.cfg.mastery_threshold
    assert info["hidden"]["true_mastery"].max() == 0.6
    assert info["reward_components"]["mastery_bonus"] == 0
    assert not env.bonus_paid.any()
    env.student.mastery[0] = 0.9
    assert env.step(LESSON)[-1]["reward_components"]["mastery_bonus"] == 1
    assert env.step(LESSON)[-1]["reward_components"]["mastery_bonus"] == 0


def test_sampled_assessment_rejects_zero_items():
    with pytest.raises(ValueError, match="at least one item"):
        HiddenAssessment("sampled", 0)


def test_bonus_paid_once_per_topic():
    env = MainLearningEnv(profile={"initial_mastery": 0.0, "randomize": False})
    env.reset(seed=0)
    env.student.mastery[0] = 0.9
    _, _, _, _, info = env.step(HARD)
    total_bonus = info["reward_components"]["mastery_bonus"]
    for _ in range(10):
        _, _, _, _, info = env.step(HARD)
        total_bonus += info["reward_components"]["mastery_bonus"]
    assert total_bonus == 1.0
    literal = MainLearningEnv(profile={"initial_mastery": 0.0, "randomize": False}, bonus_once_per_topic=False)
    literal.reset(seed=0)
    literal.student.mastery[0] = 0.9
    farmed = sum(literal.step(HARD)[4]["reward_components"]["mastery_bonus"] for _ in range(10))
    assert farmed >= 9          # the literal formula IS farmable -> modification justified


def test_delta_mastery_telescopes():
    """Sum of dmastery = final - initial assessed mastery: forget/relearn cycles earn nothing."""
    env = MainLearningEnv(profile="forgetful")
    _, info = env.reset(seed=5)
    a0 = env.assessed.sum()
    total = 0.0
    rng = np.random.default_rng(0)
    for _ in range(60):
        _, _, te, tr, info = env.step(int(rng.choice(np.flatnonzero(info["action_mask"]))))
        total += info["reward_components"]["delta_mastery"]
        if te or tr:
            break
    assert np.isclose(total, env.assessed.sum() - a0)


def test_reward_farming_probes_lose_to_sensible_tutor():
    env = MainLearningEnv()
    seeds = range(20000, 20030)
    mean = {n: np.mean([run_episode(env, POLICIES[n], s)["return"] for s in seeds])
            for n in ("zpd_tutor",) + HACKING_PROBES}
    for probe in HACKING_PROBES:
        assert mean["zpd_tutor"] > mean[probe], (probe, mean)
