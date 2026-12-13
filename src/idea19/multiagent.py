"""Member 5: Cooperative Two-Agent MC Tutor (Topic Agent + Difficulty Agent)."""
from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np

from .env import encode_action


class TwoAgentMCTutor:
    """Topic Agent (4 actions) + Difficulty Agent (3 actions) trained cooperatively with MC."""

    def __init__(
        self,
        n_states: int = 81,
        n_topics: int = 4,
        n_difficulties: int = 3,
        gamma: float = 0.95,
        epsilon: float = 0.25,
        epsilon_end: float = 0.05,
        seed: int = 0,
    ):
        self.n_states = int(n_states)
        self.n_topics = int(n_topics)
        self.n_difficulties = int(n_difficulties)
        self.gamma = float(gamma)
        self.epsilon_start = float(epsilon)
        self.epsilon = float(epsilon)
        self.epsilon_end = float(epsilon_end)
        self.rng = np.random.default_rng(seed)

        self.Q_topic = np.zeros((self.n_states, self.n_topics), dtype=float)
        self.N_topic = np.zeros((self.n_states, self.n_topics), dtype=int)

        self.Q_diff = np.zeros((self.n_states * self.n_topics, self.n_difficulties), dtype=float)
        self.N_diff = np.zeros((self.n_states * self.n_topics, self.n_difficulties), dtype=int)

        self.episode_returns: List[float] = []
        self.episode_lengths: List[int] = []

    def _diff_state(self, s: int, topic: int) -> int:
        return int(s) * self.n_topics + int(topic)

    def select_action_parts(self, s: int, greedy: bool = False) -> Tuple[int, int, int]:
        if not greedy and self.rng.random() < self.epsilon:
            t = int(self.rng.integers(self.n_topics))
        else:
            q_t = self.Q_topic[s]
            t = int(self.rng.choice(np.flatnonzero(q_t == q_t.max())))

        ds = self._diff_state(s, t)
        if not greedy and self.rng.random() < self.epsilon:
            d = int(self.rng.integers(self.n_difficulties))
        else:
            q_d = self.Q_diff[ds]
            d = int(self.rng.choice(np.flatnonzero(q_d == q_d.max())))

        return encode_action(t, d), t, d

    def select_action(self, s: int, greedy: bool = False) -> int:
        a, _, _ = self.select_action_parts(s, greedy=greedy)
        return a

    def train(self, env, n_episodes: int = 2000) -> Dict[str, List[float]]:
        for ep_idx in range(n_episodes):
            frac = ep_idx / max(1, n_episodes - 1)
            self.epsilon = self.epsilon_start + (self.epsilon_end - self.epsilon_start) * frac

            s = env.reset(seed=int(self.rng.integers(2 ** 31)))
            done = False
            traj: List[Tuple[int, int, int, float]] = []
            while not done:
                a, t, d = self.select_action_parts(s, greedy=False)
                ns, r, done, _ = env.step(a)
                traj.append((s, t, d, float(r)))
                s = ns

            self.episode_returns.append(float(sum(x[3] for x in traj)))
            self.episode_lengths.append(len(traj))

            G = 0.0
            returns_rev: List[Tuple[int, int, int, float]] = []
            for st, t, d, r in reversed(traj):
                G = self.gamma * G + r
                returns_rev.append((st, t, d, G))

            seen_topic = set()
            seen_diff = set()
            for st, t, d, g_val in reversed(returns_rev):
                if (st, t) not in seen_topic:
                    seen_topic.add((st, t))
                    self.N_topic[st, t] += 1
                    self.Q_topic[st, t] += (g_val - self.Q_topic[st, t]) / self.N_topic[st, t]

                ds = self._diff_state(st, t)
                if (ds, d) not in seen_diff:
                    seen_diff.add((ds, d))
                    self.N_diff[ds, d] += 1
                    self.Q_diff[ds, d] += (g_val - self.Q_diff[ds, d]) / self.N_diff[ds, d]

        return {"returns": self.episode_returns, "lengths": self.episode_lengths}
