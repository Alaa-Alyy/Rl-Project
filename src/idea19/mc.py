"""Member 3 (RL Technique #1): Monte Carlo Prediction and On-Policy MC Control."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np


def generate_episode(env, policy_fn, seed: Optional[int] = None, exploring_start: bool = False, rng=None) -> List[Tuple[int, int, float]]:
    """Run one episode and return list of (s, a, r) tuples."""
    s = env.reset(seed=seed)
    if exploring_start and rng is not None:
        s = int(rng.integers(env.n_states - 1))
        env.state = s
    episode: List[Tuple[int, int, float]] = []
    done = False
    while not done:
        a = int(rng.integers(env.n_actions)) if (exploring_start and not episode and rng is not None) else int(policy_fn(s))
        ns, r, done, _ = env.step(a)
        episode.append((s, a, float(r)))
        s = ns
    return episode


def mc_prediction(
    env,
    policy: np.ndarray,
    n_episodes: int = 1000,
    gamma: float = 0.95,
    first_visit: bool = True,
    seed: int = 0,
) -> np.ndarray:
    """First-visit or every-visit MC prediction for V_pi."""
    rng = np.random.default_rng(seed)
    V = np.zeros(env.n_states, dtype=float)
    N = np.zeros(env.n_states, dtype=float)

    for _ in range(n_episodes):
        ep = generate_episode(env, lambda s: int(policy[s]), seed=int(rng.integers(2 ** 31)))
        G = 0.0
        visited = set()
        returns_rev: List[Tuple[int, float]] = []
        for s, _, r in reversed(ep):
            G = gamma * G + r
            returns_rev.append((s, G))
        for s, g_val in reversed(returns_rev):
            if first_visit and s in visited:
                continue
            visited.add(s)
            N[s] += 1.0
            V[s] += (g_val - V[s]) / N[s]
    return V


class TabularAgentBase:
    """Shared interface for Member 3, 4, 5, 6 tabular agents."""

    def __init__(self, n_states: int = 81, n_actions: int = 12, gamma: float = 0.95, seed: int = 0):
        self.n_states = int(n_states)
        self.n_actions = int(n_actions)
        self.gamma = float(gamma)
        self.rng = np.random.default_rng(seed)
        self.Q = np.zeros((self.n_states, self.n_actions), dtype=float)
        self.N = np.zeros((self.n_states, self.n_actions), dtype=int)
        self.episode_returns: List[float] = []
        self.episode_lengths: List[int] = []

    def save(self, path: str | Path) -> None:
        np.savez(path, Q=self.Q, N=self.N, returns=np.asarray(self.episode_returns), lengths=np.asarray(self.episode_lengths))

    def load(self, path: str | Path) -> None:
        with np.load(path) as data:
            self.Q = data["Q"].copy()
            self.N = data["N"].copy()
            self.episode_returns = data["returns"].tolist() if "returns" in data.files else []
            self.episode_lengths = data["lengths"].tolist() if "lengths" in data.files else []


class OnPolicyMCAgent(TabularAgentBase):
    """On-policy epsilon-greedy (or exploring starts) Monte Carlo control."""

    def __init__(
        self,
        n_states: int = 81,
        n_actions: int = 12,
        gamma: float = 0.95,
        epsilon: float = 0.2,
        epsilon_end: float = 0.05,
        first_visit: bool = True,
        exploring_starts: bool = False,
        alpha: Optional[float] = None,
        seed: int = 0,
    ):
        super().__init__(n_states=n_states, n_actions=n_actions, gamma=gamma, seed=seed)
        self.epsilon_start = float(epsilon)
        self.epsilon = float(epsilon)
        self.epsilon_end = float(epsilon_end)
        self.first_visit = bool(first_visit)
        self.exploring_starts = bool(exploring_starts)
        self.alpha = alpha

    def select_action(self, s: int, greedy: bool = False) -> int:
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        q_row = self.Q[s]
        best = np.flatnonzero(q_row == q_row.max())
        return int(self.rng.choice(best))

    def train(self, env, n_episodes: int = 2000) -> Dict[str, List[float]]:
        for ep_idx in range(n_episodes):
            frac = ep_idx / max(1, n_episodes - 1)
            self.epsilon = self.epsilon_start + (self.epsilon_end - self.epsilon_start) * frac

            ep = generate_episode(
                env,
                lambda s: self.select_action(s, greedy=False),
                seed=int(self.rng.integers(2 ** 31)),
                exploring_start=self.exploring_starts,
                rng=self.rng,
            )
            self.episode_returns.append(float(sum(r for _, _, r in ep)))
            self.episode_lengths.append(len(ep))

            G = 0.0
            sa_returns: List[Tuple[int, int, float]] = []
            for s, a, r in reversed(ep):
                G = self.gamma * G + r
                sa_returns.append((s, a, G))

            visited = set()
            for s, a, g_val in reversed(sa_returns):
                if self.first_visit and (s, a) in visited:
                    continue
                visited.add((s, a))
                self.N[s, a] += 1
                step_size = self.alpha if self.alpha is not None else (1.0 / self.N[s, a])
                self.Q[s, a] += step_size * (g_val - self.Q[s, a])

        return {"returns": self.episode_returns, "lengths": self.episode_lengths}
