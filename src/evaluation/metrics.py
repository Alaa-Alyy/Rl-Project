"""Runs one episode and scores it on the 5 evaluation metrics.

Reads true mastery from info["hidden"] only to score the policy afterwards;
the policy itself never sees it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional

import numpy as np

from src.environment import MainLearningEnv

MASTERY_THRESHOLD = 0.8


@dataclass
class EpisodeResult:
    cumulative_reward: float
    learning_gain: float
    steps_to_mastery: int                # horizon if the threshold was never reached
    reached_mastery: bool
    prereq_violation_rate: float
    frustration_rate: float


def run_episode(policy, seed: int, env: Optional[MainLearningEnv] = None,
                mastery_threshold: float = MASTERY_THRESHOLD) -> EpisodeResult:
    """Play one episode with ``policy`` and return its metrics."""
    env = env if env is not None else MainLearningEnv()
    obs, info = env.reset(seed=seed)
    policy.reset()
    mask = info["action_mask"]

    initial_mastery = float(np.mean(env.initial_true_mastery))
    cumulative_reward = 0.0
    violations = 0
    frustrations = 0
    steps_to_mastery = env.horizon
    reached = initial_mastery >= mastery_threshold
    n_steps = 0

    for t in range(1, env.horizon + 1):
        action = policy.predict(obs, mask)
        obs, reward, terminated, truncated, info = env.step(action)
        n_steps = t
        cumulative_reward += reward
        violations += int(info["prereq_violation"])
        frustrations += int(info["frustrated"])
        mask = info["action_mask"]
        if not reached and float(np.mean(info["hidden"]["true_mastery"])) >= mastery_threshold:
            reached = True
            steps_to_mastery = t
        if terminated or truncated:
            break

    final_mastery = float(np.mean(info["hidden"]["true_mastery"]))
    denom = max(1e-6, 1.0 - initial_mastery)
    learning_gain = (final_mastery - initial_mastery) / denom

    return EpisodeResult(
        cumulative_reward=float(cumulative_reward),
        learning_gain=float(learning_gain),
        steps_to_mastery=steps_to_mastery,
        reached_mastery=reached,
        prereq_violation_rate=violations / n_steps,
        frustration_rate=frustrations / n_steps,
    )


def confidence_interval_95(values: np.ndarray) -> float:
    """Half-width of the mean's 95% CI (report as mean +/- this)."""
    n = len(values)
    if n < 2:
        return float("nan")
    return float(1.96 * np.std(values, ddof=1) / np.sqrt(n))


def summarize(results: List[EpisodeResult]) -> dict:
    """{metric: (mean, ci95)} across a batch of episodes."""
    fields = ["cumulative_reward", "learning_gain", "steps_to_mastery",
             "prereq_violation_rate", "frustration_rate"]
    out = {}
    for f in fields:
        values = np.array([getattr(r, f) for r in results], dtype=float)
        out[f] = (float(values.mean()), confidence_interval_95(values))
    reached = np.array([r.reached_mastery for r in results], dtype=float)
    out["mastery_reach_rate"] = (float(reached.mean()), confidence_interval_95(reached))
    return out


def evaluate_policy(policy_factory: Callable[[], object], n_episodes: int = 200,
                    base_seed: int = 30000, env_kwargs: Optional[dict] = None) -> dict:
    """Run and score ``n_episodes`` episodes (default: 200 test seeds from 30000).

    ``policy_factory`` must return a new policy instance each call so one
    episode's state can't leak into the next.
    """
    env_kwargs = env_kwargs or {}
    results = []
    for i in range(n_episodes):
        env = MainLearningEnv(**env_kwargs)
        policy = policy_factory()
        results.append(run_episode(policy, seed=base_seed + i, env=env))
    return summarize(results)
