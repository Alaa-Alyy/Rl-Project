"""Exact value iteration on an enumerated (P, R) model — the gold-standard
optimal policy that tabular Q-learning gets sanity-checked against."""
from __future__ import annotations

from typing import Tuple

import numpy as np


def value_iteration(P: np.ndarray, R: np.ndarray, gamma: float = 0.95,
                    tol: float = 1e-8, max_iters: int = 10_000) -> Tuple[np.ndarray, np.ndarray]:
    """V*(s) = max_a sum_s' P(s'|s,a) [R(s,a,s') + gamma V*(s')]. Returns (V, greedy_policy)."""
    expected_r = np.einsum("ijk,ijk->ij", P, R)       # r(s, a)
    V = np.zeros(P.shape[0])
    for _ in range(max_iters):
        Q = expected_r + gamma * np.einsum("ijk,k->ij", P, V)
        V_new = Q.max(axis=1)
        if np.max(np.abs(V_new - V)) < tol:
            V = V_new
            break
        V = V_new
    Q = expected_r + gamma * np.einsum("ijk,k->ij", P, V)
    return V, Q.argmax(axis=1)
