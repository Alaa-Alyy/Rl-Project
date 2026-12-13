"""Member 4 (RL Technique #2): Off-Policy MC Control (Naive, Ordinary IS, Weighted IS)."""
from __future__ import annotations

from typing import Dict, List
import numpy as np

from .mc import TabularAgentBase, generate_episode


class OffPolicyMCAgent(TabularAgentBase):
    """Off-policy Monte Carlo control with epsilon-greedy behavior policy b and greedy target pi."""

    VALID_VARIANTS = ("weighted_is", "ordinary_is", "naive")

    def __init__(
        self,
        n_states: int = 81,
        n_actions: int = 12,
        gamma: float = 0.95,
        epsilon: float = 0.25,
        variant: str = "weighted_is",
        seed: int = 0,
    ):
        if variant not in self.VALID_VARIANTS:
            raise ValueError(f"variant must be one of {self.VALID_VARIANTS}")
        super().__init__(n_states=n_states, n_actions=n_actions, gamma=gamma, seed=seed)
        self.epsilon = float(epsilon)
        self.variant = variant
        self.C = np.zeros((self.n_states, self.n_actions), dtype=float)

    def behavior_prob(self, s: int, a: int) -> float:
        greedy_a = int(np.argmax(self.Q[s]))
        base = self.epsilon / self.n_actions
        return (1.0 - self.epsilon + base) if a == greedy_a else base

    def _behavior_action(self, s: int) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        q_row = self.Q[s]
        best = np.flatnonzero(q_row == q_row.max())
        return int(self.rng.choice(best))

    def select_action(self, s: int, greedy: bool = True) -> int:
        if not greedy:
            return self._behavior_action(s)
        q_row = self.Q[s]
        best = np.flatnonzero(q_row == q_row.max())
        return int(self.rng.choice(best))

    def train(self, env, n_episodes: int = 2000) -> Dict[str, List[float]]:
        for _ in range(n_episodes):
            ep = generate_episode(
                env,
                self._behavior_action,
                seed=int(self.rng.integers(2 ** 31)),
            )
            self.episode_returns.append(float(sum(r for _, _, r in ep)))
            self.episode_lengths.append(len(ep))

            G = 0.0
            W = 1.0
            for s, a, r in reversed(ep):
                G = self.gamma * G + r
                self.N[s, a] += 1

                if self.variant == "naive":
                    self.Q[s, a] += (G - self.Q[s, a]) / self.N[s, a]
                    continue

                if self.variant == "ordinary_is":
                    self.C[s, a] += 1.0
                    self.Q[s, a] += (W * G - self.Q[s, a]) / self.C[s, a]
                else:  # weighted_is
                    self.C[s, a] += W
                    if self.C[s, a] > 0:
                        self.Q[s, a] += (W / self.C[s, a]) * (G - self.Q[s, a])

                target_a = int(np.argmax(self.Q[s]))
                if a != target_a:
                    break
                b_prob = max(1e-8, self.behavior_prob(s, a))
                W = min(W / b_prob, 1e6)

        return {"returns": self.episode_returns, "lengths": self.episode_lengths}
