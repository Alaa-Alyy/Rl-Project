"""Runs every baseline policy through full episodes and checks it only ever
plays valid (unmasked) actions, across several seeds."""
import numpy as np
import pytest

from src.environment import MainLearningEnv
from src.evaluation import BASELINE_POLICIES


def run_episode(policy, seed):
    env = MainLearningEnv()
    obs, info = env.reset(seed=seed)
    policy.reset()
    mask = info["action_mask"]
    total_reward = 0.0
    for _ in range(60):
        action = policy.predict(obs, mask)
        assert mask[action], f"{type(policy).__name__} chose a masked-out action"
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        mask = info["action_mask"]
        if terminated or truncated:
            break
    return total_reward


@pytest.mark.parametrize("name", list(BASELINE_POLICIES))
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_baseline_plays_only_valid_actions(name, seed):
    policy_cls = BASELINE_POLICIES[name]
    policy = policy_cls(seed) if name == "random" else policy_cls()
    run_episode(policy, seed)  # raises inside run_episode if an invalid action is played


def test_rule_based_eventually_advances_past_the_first_topic():
    policy = BASELINE_POLICIES["rule_based"]()
    env = MainLearningEnv(profile={"learn_rate": 0.95, "forget_rate": 0.0, "randomize": False})
    obs, info = env.reset(seed=0)
    policy.reset()
    mask = info["action_mask"]
    unlocked_counts = set()
    for _ in range(60):
        action = policy.predict(obs, mask)
        obs, reward, terminated, truncated, info = env.step(action)
        mask = info["action_mask"]
        unlocked_counts.add(info["valid_action_count"])
        if terminated or truncated:
            break
    assert max(unlocked_counts) > min(unlocked_counts)  # curriculum unlocked further topics
