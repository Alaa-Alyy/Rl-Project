"""Tabular Q-learning on StudentEnv, trained by sampling step() directly (no
access to P/R) — the sanity check that the toy environment and the exact DP
solution in dynamic_programming.py agree on a sensible policy."""
from __future__ import annotations

from typing import Tuple

import numpy as np


def train_q_learning(env, episodes: int = 5000, alpha: float = 0.1, gamma: float = 0.95,
                     epsilon_start: float = 1.0, epsilon_end: float = 0.05,
                     seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Epsilon-greedy tabular Q-learning. Returns (Q, greedy_policy)."""
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.n_states, env.n_actions))
    for ep in range(episodes):
        eps = epsilon_start + (epsilon_end - epsilon_start) * ep / max(1, episodes - 1)
        s = env.reset(seed=int(rng.integers(2 ** 31)))
        done = False
        while not done:
            if rng.random() < eps:
                a = int(rng.integers(env.n_actions))
            else:
                a = int(np.argmax(Q[s]))
            s2, r, done, info = env.step(a)
            # Bootstrap on truncation (horizon cutoff, state still has value);
            # only the true terminal state gets a zero continuation.
            target = r if info["terminated"] else r + gamma * np.max(Q[s2])
            Q[s, a] += alpha * (target - Q[s, a])
            s = s2
    return Q, Q.argmax(axis=1)


def evaluate_tabular_policy(env, policy: np.ndarray, n_episodes: int = 200, seed: int = 0) -> float:
    """Mean return of a greedy ``state -> action`` policy over fresh episodes."""
    rng = np.random.default_rng(seed)
    returns = []
    for _ in range(n_episodes):
        s = env.reset(seed=int(rng.integers(2 ** 31)))
        done, total = False, 0.0
        while not done:
            s, r, done, _ = env.step(int(policy[s]))
            total += r
        returns.append(total)
    return float(np.mean(returns))
