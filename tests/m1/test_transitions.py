"""Stochastic transitions, forgetting and the Monte Carlo law-of-large-numbers check."""
import numpy as np
import pytest

from src.environment import MainLearningEnv, StudentEnv
from src.environment.encoding import EASY, LESSON


def test_studentenv_prerequisite_scales_learning_and_penalizes_violation():
    """StudentEnv keeps every action available but models unmet prerequisites."""
    env = StudentEnv("average")
    unmet_levels = [0, 0, 0, 0, 0]
    met_levels = [1, 0, 0, 0, 0]
    topic, difficulty = 1, 1  # multiplication/division follows whole-number addition

    p_unmet = env.learn_probability(unmet_levels, topic, difficulty)
    p_met = env.learn_probability(met_levels, topic, difficulty)
    assert not env.prerequisites_met(unmet_levels, topic)
    assert env.prerequisites_met(met_levels, topic)
    assert np.isclose(p_unmet, p_met * env.cfg.prereq_block_factor)

    state = env.encode_state(unmet_levels)
    action = env.encode_action(topic, difficulty)
    outcomes = env._enumerate_outcomes(state, action)
    assert outcomes and all(outcome.prereq_violation for outcome in outcomes)
    for outcome in outcomes:
        reward_without_prerequisite_penalty = (
            env.cfg.reward.level_gain * outcome.levels_gained
            - env.cfg.reward.level_loss * outcome.levels_lost
            - env.cfg.reward.step_cost
            - env.cfg.reward.mismatch * float(outcome.mismatch)
            + (env.cfg.reward.completion if outcome.next_state == env.terminal_state else 0.0)
        )
        assert np.isclose(
            outcome.reward + env.cfg.reward.prereq,
            reward_without_prerequisite_penalty,
        )


def test_main_transitions_are_stochastic():
    env = MainLearningEnv(profile="average")
    outcomes = set()
    for seed in range(20):
        env.reset(seed=seed)
        env.step(LESSON)
        outcomes.add(round(float(env.student.mastery[0]), 6))
    assert len(outcomes) > 1


def test_forgetting_reduces_mastery_over_time():
    env = MainLearningEnv(profile={"forget_rate": 0.9, "learn_rate": 0.9, "randomize": False})
    env.reset(seed=0)
    for _ in range(5):
        env.step(LESSON)                                       # learn Variables
    peak = env.student.mastery[0]
    env.cfg.prereq_threshold = 0.0
    env._thresholds[:] = 0.0
    for _ in range(40):
        env.step(4 * 2 + LESSON)                              # study another topic
    assert env.student.mastery[0] < peak
    no_forget = MainLearningEnv(profile={"forget_rate": 0.9, "learn_rate": 0.9, "randomize": False},
                                forgetting=False, prereq_threshold=0.0)
    no_forget.reset(seed=0)
    for _ in range(5):
        no_forget.step(LESSON)
    peak2 = no_forget.student.mastery[0]
    for _ in range(40):
        no_forget.step(8)
    assert no_forget.student.mastery[0] == peak2


@pytest.mark.parametrize("profile", ["fast", "average", "slow_forgetful"])
def test_lln_step_matches_P(profile):
    """Sample one (s, a) many times; empirical frequencies must match P within a
    5-sigma binomial bound per next state (family-wise false alarm ~1e-5)."""
    env = StudentEnv(profile)
    P, R = env.get_model()
    s = env.encode_state([2, 1, 1, 0, 0])
    a = env.encode_action(2, 1)
    n = 40_000
    counts = np.zeros(env.n_states)
    rewards = np.zeros(env.n_states)
    for i in range(n):
        env.reset(seed=None if i else 123, state=s)
        s2, r, _, _ = env.step(a)
        counts[s2] += 1
        rewards[s2] += r
    emp = counts / n
    sigma = np.sqrt(P[s, a] * (1 - P[s, a]) / n)
    assert np.all(np.abs(emp - P[s, a]) <= 5 * sigma + 1e-12)
    assert set(np.flatnonzero(counts)) <= set(np.flatnonzero(P[s, a]))
    seen = counts > 0
    assert np.allclose(rewards[seen] / counts[seen], R[s, a, seen])
    exp_r = (P[s, a] * R[s, a]).sum()
    var_r = (P[s, a] * (R[s, a] - exp_r) ** 2).sum()
    assert abs(rewards.sum() / n - exp_r) <= 5 * np.sqrt(var_r / n)


def test_tabular_seed_reproducible():
    def roll(seed):
        env = StudentEnv(seed=seed)
        env.reset()
        rng = np.random.default_rng(0)
        return [env.step(int(rng.integers(env.n_actions)))[:2] for _ in range(30)]
    assert roll(1) == roll(1)
    assert roll(1) != roll(2)


def test_tabular_termination_and_truncation():
    env = StudentEnv("fast", horizon=30)
    env.reset(seed=0, state=env.encode_state([2, 2, 2, 2, 1]))
    done = False
    while not done:
        s, r, done, info = env.step(env.encode_action(4, 2))
    assert (info["terminated"] and s == env.terminal_state) or info["truncated"]
    env = StudentEnv("average", horizon=30)
    env.reset(seed=0)
    for t in range(30):
        s, r, done, info = env.step(0 if t < 29 else 0)
        if done:
            break
    assert done
    with pytest.raises(RuntimeError):
        env.step(0)
    with pytest.raises(ValueError):
        StudentEnv(horizon=10)


def test_contract_interface():
    from src.environment.interface import TabularEnvProtocol
    env = StudentEnv(seed=0)
    assert isinstance(env, TabularEnvProtocol)
    s = env.reset()
    assert s == 0
    s2, r, done, info = env.step(0)
    assert 0 <= s2 < env.n_states and isinstance(r, float) and isinstance(done, bool)


def test_fifth_topic_action_can_increase_mastery():
    env = StudentEnv("fast", seed=17)
    state = env.encode_state([2, 2, 2, 2, 0])
    action = env.encode_action(topic=4, difficulty=2)
    env.reset(state=state)
    _, _, _, info = env.step(action)
    assert info["topic"] == 4
    assert info["learn_probability"] > 0
    assert len(info["levels"]) == 5


def test_tabular_rates_use_per_skill_bkt_when_available():
    env = StudentEnv("average")
    params = env.per_skill_parameters["Proportion"]
    learn, forget = env.effective_skill_rates(4)
    assert np.isclose(learn, params["learn"])
    assert np.isclose(forget, params["forget"])
