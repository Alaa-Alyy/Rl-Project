"""Replay buffer storing the per-head reward vector and the next-state action mask."""
from __future__ import annotations

from collections import deque

import numpy as np


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, n_actions: int, n_heads: int, seed: int = 0):
        self.capacity, self.size, self.ptr = capacity, 0, 0
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), np.float32)
        self.action = np.zeros(capacity, np.int64)
        self.reward = np.zeros((capacity, n_heads), np.float32)
        self.discount = np.ones(capacity, np.float32)       # gamma**k of the (n-step) transition
        self.done = np.zeros(capacity, np.float32)          # TRUE termination only (not time-limit)
        self.next_mask = np.ones((capacity, n_actions), bool)
        self.rng = np.random.default_rng(seed)

    def add(self, obs, action, reward_vec, next_obs, done, next_mask, discount: float = 0.95) -> None:
        i = self.ptr
        self.obs[i], self.action[i], self.reward[i] = obs, action, reward_vec
        self.next_obs[i], self.done[i], self.next_mask[i] = next_obs, float(done), next_mask
        self.discount[i] = discount
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict:
        idx = self.rng.integers(0, self.size, size=batch_size)
        return {k: getattr(self, k)[idx] for k in
                ("obs", "action", "reward", "next_obs", "done", "next_mask", "discount")}

    def __len__(self) -> int:
        return self.size


class NStepAccumulator:
    """Turns 1-step transitions into n-step ones: R = sum_j gamma^j r_j, bootstrap with gamma^k.

    push() returns ready transitions (obs, action, R, next_obs, done, next_mask, discount) that
    can be passed straight to ReplayBuffer.add(*t). Call flush() when an episode ends WITHOUT
    termination (time limit) so the leftover steps are stored and still bootstrap.
    """

    def __init__(self, n: int, gamma: float):
        self.n, self.gamma, self.q = n, gamma, deque()

    def _emit(self, items):
        R = sum((self.gamma ** j) * it[2] for j, it in enumerate(items))
        last = items[-1]
        return (items[0][0], items[0][1], R, last[3], last[5], last[4], self.gamma ** len(items))

    def push(self, obs, action, rvec, next_obs, terminated, next_mask):
        self.q.append((obs, action, np.asarray(rvec, np.float32), next_obs, next_mask, bool(terminated)))
        out = []
        if terminated:
            items = list(self.q)
            out = [self._emit(items[i:]) for i in range(len(items))]
            self.q.clear()
        elif len(self.q) == self.n:
            out = [self._emit(list(self.q))]
            self.q.popleft()
        return out

    def flush(self):
        items = list(self.q)
        self.q.clear()
        return [self._emit(items[i:]) for i in range(len(items))]
