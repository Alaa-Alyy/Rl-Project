"""Heuristic baseline policies for MainLearningEnv.

Every baseline exposes the same interface a trained agent would:

    action = policy.predict(obs, mask)

so the evaluation runner can drive baselines and RL agents (Double DQN,
MaskablePPO) through identical code, and call ``policy.reset()`` between
episodes for any baseline that keeps state.
"""
from __future__ import annotations

from typing import Dict, Type

import numpy as np

from src.environment.encoding import EASY, HARD, LESSON, N_ACTIVITIES, encode_action


def _n_topics(mask: np.ndarray) -> int:
    return len(mask) // N_ACTIVITIES


def _unlocked_topics(mask: np.ndarray) -> list:
    n = _n_topics(mask)
    return [k for k in range(n) if mask[k * N_ACTIVITIES]]


def _safe_action(action: int, mask: np.ndarray) -> int:
    """Fall back to any valid action if the chosen one turns out to be masked."""
    return action if mask[action] else int(np.flatnonzero(mask)[0])


class FixedPathPolicy:
    """Course order: teach a lesson on the earliest unlocked topic once, then
    give easy practice on it until the curriculum unlocks the next one."""

    def reset(self) -> None:
        self._seen: Dict[int, int] = {}

    def predict(self, obs: np.ndarray, mask: np.ndarray) -> int:
        if not hasattr(self, "_seen"):
            self.reset()
        topic = min(_unlocked_topics(mask))
        activity = LESSON if self._seen.get(topic, 0) == 0 else EASY
        self._seen[topic] = self._seen.get(topic, 0) + 1
        return _safe_action(encode_action(topic, activity, _n_topics(mask)), mask)


class RandomValidPolicy:
    """Uniform random choice among the currently valid (unmasked) actions."""

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def reset(self) -> None:
        pass

    def predict(self, obs: np.ndarray, mask: np.ndarray) -> int:
        return int(self.rng.choice(np.flatnonzero(mask)))


class GreedyWeakestPolicy:
    """Always targets the weakest unlocked topic (lowest mastery estimate)
    with easy practice."""

    def reset(self) -> None:
        pass

    def predict(self, obs: np.ndarray, mask: np.ndarray) -> int:
        n = _n_topics(mask)
        mastery = obs[:n]
        unlocked = _unlocked_topics(mask)
        topic = min(unlocked, key=lambda k: mastery[k])
        return _safe_action(encode_action(topic, EASY, n), mask)


class RuleBasedPolicy:
    """Stays on the weakest unlocked topic below the success threshold,
    practising at an easy or hard level depending on how far it has come,
    and advances once the threshold is reached."""

    def __init__(self, threshold: float = 0.8):
        self.threshold = threshold

    def reset(self) -> None:
        pass

    def predict(self, obs: np.ndarray, mask: np.ndarray) -> int:
        n = _n_topics(mask)
        mastery = obs[:n]
        unlocked = _unlocked_topics(mask)
        below = [k for k in unlocked if mastery[k] < self.threshold]
        topic = min(below, key=lambda k: mastery[k]) if below else min(unlocked)
        activity = HARD if mastery[topic] >= 0.5 else EASY
        return _safe_action(encode_action(topic, activity, n), mask)


BASELINE_POLICIES: Dict[str, Type] = {
    "fixed_path": FixedPathPolicy,
    "random": RandomValidPolicy,
    "greedy": GreedyWeakestPolicy,
    "rule_based": RuleBasedPolicy,
}
