"""Minimal Expectation-Maximisation (Baum-Welch) fitter for standard BKT.

Used only when pyBKT is not installed, and by the unit tests as an
independent parameter-recovery check. Model per skill (two hidden states,
0 = unlearned, 1 = learned):

    P(L0) = prior, P(0->1) = learn, P(1->0) = forget,
    P(correct | 1) = 1 - slip, P(correct | 0) = guess.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np


def _forward_backward(obs: np.ndarray, prior, A, B):
    T = len(obs)
    alpha = np.zeros((T, 2))
    beta = np.ones((T, 2))
    scale = np.zeros(T)
    e = B[:, obs].T                          # (T, 2) emission probabilities
    alpha[0] = np.array([1 - prior, prior]) * e[0]
    scale[0] = alpha[0].sum()
    alpha[0] /= scale[0]
    for t in range(1, T):
        alpha[t] = (alpha[t - 1] @ A) * e[t]
        scale[t] = alpha[t].sum()
        alpha[t] /= scale[t]
    for t in range(T - 2, -1, -1):
        beta[t] = A @ (e[t + 1] * beta[t + 1]) / scale[t + 1]
    gamma = alpha * beta
    gamma /= gamma.sum(1, keepdims=True)
    xi = np.zeros((2, 2))
    for t in range(T - 1):
        x = alpha[t][:, None] * A * (e[t + 1] * beta[t + 1])[None, :]
        xi += x / x.sum()
    return gamma, xi, np.log(scale).sum()


def fit_bkt_em(sequences: Sequence[Sequence[int]], forgets: bool = False, n_iter: int = 200,
               n_restarts: int = 5, seed: int = 0, tol: float = 1e-6) -> Dict[str, float]:
    """Fit one skill. ``sequences``: list of 0/1 answer sequences, one per student."""
    rng = np.random.default_rng(seed)
    seqs: List[np.ndarray] = [np.asarray(s, dtype=int) for s in sequences if len(s) > 0]
    best = None
    for _ in range(n_restarts):
        prior, learn = rng.uniform(0.05, 0.6), rng.uniform(0.05, 0.4)
        guess, slip = rng.uniform(0.05, 0.3), rng.uniform(0.05, 0.2)
        forget = rng.uniform(0.0, 0.1) if forgets else 0.0
        prev = -np.inf
        for _ in range(n_iter):
            A = np.array([[1 - learn, learn], [forget, 1 - forget]])
            B = np.array([[1 - guess, guess], [slip, 1 - slip]])   # B[state, obs]
            g_first = np.zeros(2)
            xi_tot = np.zeros((2, 2))
            em_num = np.zeros((2, 2))
            ll = 0.0
            for o in seqs:
                gamma, xi, l = _forward_backward(o, prior, A, B)
                ll += l
                g_first += gamma[0]
                xi_tot += xi
                for v in (0, 1):
                    em_num[:, v] += gamma[o == v].sum(0)
            prior = g_first[1] / g_first.sum()
            learn = xi_tot[0, 1] / max(xi_tot[0].sum(), 1e-12)
            forget = xi_tot[1, 0] / max(xi_tot[1].sum(), 1e-12) if forgets else 0.0
            guess = em_num[0, 1] / max(em_num[0].sum(), 1e-12)
            slip = em_num[1, 0] / max(em_num[1].sum(), 1e-12)
            prior, learn, guess, slip = (float(np.clip(v, 1e-4, 1 - 1e-4)) for v in (prior, learn, guess, slip))
            if ll - prev < tol:
                break
            prev = ll
        # identifiability: the "learned" state must be the one with more correct answers
        if guess + slip >= 1.0:
            guess, slip = 1 - slip, 1 - guess
        cand = {"prior": prior, "learns": learn, "guesses": guess, "slips": slip, "forgets": forget,
                "loglik": float(prev)}
        if best is None or cand["loglik"] > best["loglik"]:
            best = cand
    return best


def simulate_bkt(n_students: int, n_opportunities: int, prior: float, learn: float, guess: float,
                 slip: float, forget: float = 0.0, seed: int = 0) -> List[List[int]]:
    """Generate answer sequences from a standard BKT model (for recovery tests)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_students):
        k = rng.random() < prior
        seq = []
        for _ in range(n_opportunities):
            seq.append(int(rng.random() < ((1 - slip) if k else guess)))
            k = (rng.random() >= forget) if k else (rng.random() < learn)
        out.append(seq)
    return out
