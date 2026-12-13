"""Member 2: Dynamic Programming (Policy Eval, Value Iteration, Policy Iteration), Baselines, Evaluation."""
from __future__ import annotations

from typing import Callable, Dict, Tuple
import numpy as np

from .env import Idea19StudentEnv, decode_state, encode_action


def policy_evaluation(
    P: np.ndarray,
    R: np.ndarray,
    policy: np.ndarray,
    gamma: float = 0.95,
    tol: float = 1e-8,
    max_iters: int = 10_000,
) -> np.ndarray:
    """Iterative policy evaluation for a deterministic policy pi[s] -> a."""
    n_states = P.shape[0]
    V = np.zeros(n_states, dtype=float)
    s_idx = np.arange(n_states)
    expected_r = np.einsum("ijk,ijk->ij", P, R)
    for _ in range(max_iters):
        p_pi = P[s_idx, policy]
        r_pi = expected_r[s_idx, policy]
        V_new = r_pi + gamma * (p_pi @ V)
        if np.max(np.abs(V_new - V)) < tol:
            return V_new
        V = V_new
    return V


def value_iteration(
    P: np.ndarray,
    R: np.ndarray,
    gamma: float = 0.95,
    tol: float = 1e-8,
    max_iters: int = 10_000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (V*, Q*, pi*) via Value Iteration."""
    expected_r = np.einsum("ijk,ijk->ij", P, R)
    V = np.zeros(P.shape[0], dtype=float)
    for _ in range(max_iters):
        Q = expected_r + gamma * np.einsum("ijk,k->ij", P, V)
        V_new = Q.max(axis=1)
        if np.max(np.abs(V_new - V)) < tol:
            V = V_new
            break
        V = V_new
    Q = expected_r + gamma * np.einsum("ijk,k->ij", P, V)
    return V, Q, Q.argmax(axis=1)


def policy_iteration(
    P: np.ndarray,
    R: np.ndarray,
    gamma: float = 0.95,
    tol: float = 1e-8,
    max_iters: int = 1_000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (V*, Q*, pi*) via Policy Iteration."""
    n_states = P.shape[0]
    policy = np.zeros(n_states, dtype=int)
    expected_r = np.einsum("ijk,ijk->ij", P, R)
    for _ in range(max_iters):
        V = policy_evaluation(P, R, policy, gamma=gamma, tol=tol)
        Q = expected_r + gamma * np.einsum("ijk,k->ij", P, V)
        new_policy = Q.argmax(axis=1)
        if np.array_equal(new_policy, policy):
            return V, Q, new_policy
        policy = new_policy
    V = policy_evaluation(P, R, policy, gamma=gamma, tol=tol)
    Q = expected_r + gamma * np.einsum("ijk,k->ij", P, V)
    return V, Q, policy


class RandomPolicy:
    def __init__(self, n_actions: int = 12, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.n_actions = n_actions

    def select_action(self, s: int, greedy: bool = True) -> int:
        return int(self.rng.integers(self.n_actions))


class FixedCurriculumPolicy:
    """Cycles through topics 0..3 at Medium difficulty."""
    def select_action(self, s: int, greedy: bool = True) -> int:
        levels = decode_state(s)
        for t, lv in enumerate(levels):
            if lv < 2:
                return encode_action(t, 1)
        return encode_action(0, 1)


class GreedyRulePolicy:
    """Recommends the first unmastered topic at difficulty matching its current mastery."""
    def select_action(self, s: int, greedy: bool = True) -> int:
        levels = decode_state(s)
        for t, lv in enumerate(levels):
            if lv < 2:
                return encode_action(t, lv)
        return encode_action(3, 2)


def evaluate_tabular_agent(
    env: Idea19StudentEnv,
    select_fn: Callable[[int], int],
    n_episodes: int = 200,
    seed: int = 0,
) -> Dict[str, float]:
    """Evaluate any policy function select_fn(s) -> action_id over n_episodes."""
    rng = np.random.default_rng(seed)
    returns, lengths, successes, final_masteries = [], [], [], []
    for _ in range(n_episodes):
        s = env.reset(seed=int(rng.integers(2 ** 31)))
        done = False
        ep_ret = 0.0
        steps = 0
        while not done:
            a = int(select_fn(s))
            s, r, done, info = env.step(a)
            ep_ret += r
            steps += 1
        returns.append(ep_ret)
        lengths.append(steps)
        successes.append(1.0 if s == env.terminal_state else 0.0)
        final_masteries.append(float(np.mean(decode_state(s))) / 2.0)

    ret_arr = np.asarray(returns, dtype=float)
    ci95 = float(1.96 * np.std(ret_arr, ddof=1) / np.sqrt(len(ret_arr))) if len(ret_arr) > 1 else 0.0
    return {
        "mean_return": float(ret_arr.mean()),
        "ci95_return": ci95,
        "mean_steps": float(np.mean(lengths)),
        "success_rate": float(np.mean(successes)),
        "final_mastery": float(np.mean(final_masteries)),
    }
