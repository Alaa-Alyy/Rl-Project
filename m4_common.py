"""Shared helpers for the Member 4 experiment scripts (statistics, evaluation, plotting, resumable runs)."""
from __future__ import annotations

import csv
import json
import os
import platform
import sys
import time
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np

from experiments.common_m3 import T95
from src.agents.ppo.agent import PPOConfig, load_model, train_ppo
from src.agents.ppo.envs import RecordingEnv
from src.agents.ppo.policy import PPOPolicy
from src.environment.config import TEST_SEED_BASE, VALIDATION_SEED_BASE
from src.evaluation.metrics import run_episode, summarize

METRICS = ["cumulative_reward", "learning_gain", "steps_to_mastery", "prereq_violation_rate", "frustration_rate",
           "mastery_reach_rate"]
EXTRA = ["revision_frequency", "forgetting_events", "retention_ratio", "final_mastery"]
SPLIT_BASE = {"validation": VALIDATION_SEED_BASE, "test": TEST_SEED_BASE}
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Clock:
    """Wall-clock budget shared by resumable scripts (the sandbox kills calls after ~300 s)."""

    def __init__(self, seconds: Optional[float]):
        self.t0, self.seconds = time.time(), seconds

    def left(self) -> float:
        return float("inf") if self.seconds is None else self.seconds - (time.time() - self.t0)

    def expired(self, reserve: float = 0.0) -> bool:
        return self.left() <= reserve


# ------------------------------------------------------------------ statistics
def t_ci95(values: Sequence[float]) -> float:
    """Half-width of the two-sided 95% t-interval of the mean across independent runs/seeds."""
    v = np.asarray(values, float)
    n = len(v)
    if n < 2:
        return float("nan")
    return float(T95.get(n - 1, 1.96) * v.std(ddof=1) / np.sqrt(n))


def across_seeds(per_seed: Sequence[Dict[str, float]], metrics: Iterable[str] = METRICS) -> Dict[str, Dict[str, float]]:
    out = {}
    for m in metrics:
        v = np.array([s[m] for s in per_seed], float)
        out[m] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else float("nan"),
                  "ci95": t_ci95(v), "n_seeds": int(len(v)), "min": float(v.min()), "max": float(v.max())}
    return out


# ------------------------------------------------------------------ evaluation
def evaluate_extended(policy_factory: Callable[[], object], n_episodes: int = 200, split: str = "test",
                      env_kwargs: Optional[dict] = None, env_cls=RecordingEnv, base_seed: Optional[int] = None):
    """Member 2's ``run_episode`` + ``summarize`` (identical metric code) on a RecordingEnv that also records
    revision frequency / forgetting events / retention. Returns (summary {metric: (mean, ci95)}, per-episode rows)."""
    base = SPLIT_BASE[split] if base_seed is None else base_seed
    rows, results = [], []
    for i in range(n_episodes):
        env = env_cls(**(env_kwargs or {}))
        res = run_episode(policy_factory(), seed=base + i, env=env)
        results.append(res)
        rows.append({**res.__dict__, **env.extra_metrics()})
    summary = summarize(results)
    for k in EXTRA:
        v = np.array([r[k] for r in rows], float)
        summary[k] = (float(v.mean()), float(1.96 * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan"))
    return summary, rows


def flat(summary: Dict) -> Dict[str, float]:
    """{metric: (mean, ci)} -> {metric: mean}."""
    return {k: float(v[0]) for k, v in summary.items()}


# ------------------------------------------------------------------ run bookkeeping
def cfg_tag(cfg: PPOConfig) -> str:
    return (f"lr{cfg.lr:g}_n{cfg.n_steps}_b{cfg.batch_size}_ep{cfg.n_epochs}_g{cfg.gamma:g}_l{cfg.gae_lambda:g}"
            f"_c{cfg.clip_range:g}_e{cfg.ent_coef:g}_h{'x'.join(map(str, cfg.net_arch))}")


def run_tag(label: str, seed: int, cfg: PPOConfig) -> str:
    return f"{label}_seed{seed}_{cfg_tag(cfg)}" + ("" if cfg.use_masking else "_nomask")


def metadata(extra: Optional[dict] = None) -> dict:
    import gymnasium, sb3_contrib, stable_baselines3, torch
    return {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__,
            "torch": torch.__version__, "stable_baselines3": stable_baselines3.__version__,
            "sb3_contrib": sb3_contrib.__version__, "gymnasium": gymnasium.__version__,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"), **(extra or {})}


def write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def write_csv(path: str, rows: List[dict], cols: Optional[List[str]] = None) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    cols = cols or list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def read_csv(path: str) -> List[dict]:
    with open(path) as fh:
        return list(csv.DictReader(fh))


def load_curve(path: str, x="timesteps", y="reward", window: int = 50):
    """Training-log curve: (timesteps, moving average of ``y`` over ``window`` episodes)."""
    rows = read_csv(path)
    xs = np.array([float(r[x]) for r in rows])
    ys = np.array([float(r[y]) for r in rows])
    if len(ys) >= window:
        ker = np.ones(window) / window
        ys, xs = np.convolve(ys, ker, mode="valid"), xs[window - 1:]
    return xs, ys


def eval_checkpoint(path: str, n_episodes: int, split: str, env_kwargs: Optional[dict] = None,
                    use_mask: bool = True, extended: bool = False, deterministic: bool = True):
    model = load_model(path)
    factory = lambda: PPOPolicy(model, deterministic=deterministic, use_mask=use_mask)
    if extended:
        return evaluate_extended(factory, n_episodes, split, env_kwargs)[0]
    from src.evaluation import evaluate_policy
    return evaluate_policy(factory, n_episodes, base_seed=SPLIT_BASE[split], env_kwargs=env_kwargs)


def fit_ppo(label: str, seed: int, cfg: PPOConfig, out_dir: str, env_kwargs: Optional[dict], clock: Clock,
            milestones: Sequence[int] = (), reserve: float = 20.0) -> Optional[dict]:
    """Train (or resume) one run inside the time budget. Returns the state, ``done`` False if out of time."""
    tag = run_tag(label, seed, cfg)
    if clock.expired(reserve):
        return {"done": False, "tag": tag, "timesteps": 0}
    budget = max(clock.left() - reserve, 1.0)
    st = train_ppo(cfg, seed, tag, out_dir=out_dir, env_kwargs=env_kwargs, milestones=milestones,
                   time_budget=budget, verbose=1)
    st["tag"] = tag
    return st


# ------------------------------------------------------------------ plotting
def mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt
