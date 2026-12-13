"""MaskablePPO (sb3-contrib) on Member 1's MainLearningEnv - training, checkpoints, logging, save/load.

The official ``sb3_contrib.MaskablePPO`` implementation is used unchanged; this module only builds the
environment/model, writes logs in the project's CSV convention and handles resumable training.
"""
from __future__ import annotations

import csv
import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Optional

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from src.environment import MainLearningEnv
from .envs import PPOTrainingEnv


@dataclass
class PPOConfig:
    """Hyper-parameters. Defaults = Member 4's initial (pre-tuning) configuration."""

    steps: int = 200_000
    lr: float = 3e-4
    n_steps: int = 1024            # rollout length (one env, so = rollout steps per update)
    batch_size: int = 128
    n_epochs: int = 10
    gamma: float = 0.95            # equals the environment's documented discount
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    net_arch: List[int] = field(default_factory=lambda: [128, 128])   # same sizes for actor (pi) and critic (vf)
    use_masking: bool = True       # False = ablation A (PPO sees all 80 actions as available)
    normalize_advantage: bool = True

    def as_dict(self) -> Dict:
        return asdict(self)


def make_env(env_kwargs: Optional[dict] = None, env_cls=MainLearningEnv, seed_offset: int = 0) -> PPOTrainingEnv:
    return PPOTrainingEnv(env_cls(**(env_kwargs or {})), seed_offset=seed_offset)


def make_model(cfg: PPOConfig, env, seed: int = 0, device: str = "cpu") -> MaskablePPO:
    vec = DummyVecEnv([lambda: env])
    return MaskablePPO(
        "MlpPolicy", vec, learning_rate=cfg.lr, n_steps=cfg.n_steps, batch_size=cfg.batch_size,
        n_epochs=cfg.n_epochs, gamma=cfg.gamma, gae_lambda=cfg.gae_lambda, clip_range=cfg.clip_range,
        ent_coef=cfg.ent_coef, vf_coef=cfg.vf_coef, max_grad_norm=cfg.max_grad_norm,
        normalize_advantage=cfg.normalize_advantage,
        policy_kwargs=dict(net_arch=dict(pi=list(cfg.net_arch), vf=list(cfg.net_arch))),
        seed=seed, device=device, verbose=0)


def save_model(model: MaskablePPO, path: str) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    model.save(path)
    return path if path.endswith(".zip") else path + ".zip"


def load_model(path: str, env=None, device: str = "cpu") -> MaskablePPO:
    return MaskablePPO.load(path, env=DummyVecEnv([lambda: env]) if env is not None else None, device=device)


class _LogCallback(BaseCallback):
    """Writes one CSV row per finished episode and one per PPO update (loss, entropy, KL, clip fraction)."""

    EP_COLS = ["episode", "timesteps", "reward", "mastery_gain_assessed", "prereq_violation_rate", "steps"]
    UP_COLS = ["timesteps", "entropy_loss", "policy_gradient_loss", "value_loss", "approx_kl", "clip_fraction",
               "explained_variance"]

    def __init__(self, ep_path: str, up_path: str, first_episode: int = 0):
        super().__init__()
        self.ep_path, self.up_path, self.episode = ep_path, up_path, first_episode
        for p, cols in ((ep_path, self.EP_COLS), (up_path, self.UP_COLS)):
            os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
            if not os.path.exists(p):
                with open(p, "w", newline="") as fh:
                    csv.writer(fh).writerow(cols)

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            st = info.get("episode_stats")
            if st:
                self.episode += 1
                with open(self.ep_path, "a", newline="") as fh:
                    csv.writer(fh).writerow([self.episode, self.num_timesteps, round(st["reward"], 4),
                                             round(st["assessed_gain"], 4), round(st["prereq_violation_rate"], 4),
                                             st["steps"]])
        return True

    def _on_rollout_end(self) -> None:      # losses of the *previous* update are in the logger buffer
        v = self.model.logger.name_to_value
        if "train/entropy_loss" in v:
            with open(self.up_path, "a", newline="") as fh:
                csv.writer(fh).writerow([self.num_timesteps] + [round(float(v.get(f"train/{c}", float("nan"))), 5)
                                                                for c in self.UP_COLS[1:]])


def train_ppo(cfg: PPOConfig, seed: int, tag: str, out_dir: str = "results/m4", env_kwargs: Optional[dict] = None,
              milestones: Iterable[int] = (), time_budget: Optional[float] = None, verbose: int = 1) -> Dict:
    """Train (or resume) one MaskablePPO run.

    Files:  {out}/checkpoints/ppo_{tag}_final.zip, ppo_{tag}_step{N}.zip (milestones), ppo_{tag}_latest.zip
            {out}/logs/ppo_train_{tag}.csv (episodes), ppo_updates_{tag}.csv, state_{tag}.json
    A run interrupted by ``time_budget`` seconds is resumed by calling again with the same arguments
    (model weights/optimizer are restored; the RNG stream is not bit-identical across a resume).
    Returns the state dict ({"timesteps", "done", "milestones"}).
    """
    ck, lg = f"{out_dir}/checkpoints", f"{out_dir}/logs"
    os.makedirs(ck, exist_ok=True), os.makedirs(lg, exist_ok=True)
    state_p, latest = f"{lg}/state_{tag}.json", f"{ck}/ppo_{tag}_latest.zip"
    state = {"timesteps": 0, "done": False, "milestones": {}, "wall_seconds": 0.0}
    if os.path.exists(state_p):
        state.update(json.load(open(state_p)))
    if state["done"]:
        return state
    torch.set_num_threads(1)
    resumed = os.path.exists(latest) and state["timesteps"] > 0
    env = make_env(env_kwargs, seed_offset=0)
    if resumed:
        env._episode = state.get("episodes", 0)
        model = load_model(latest, env=env)
    else:
        model = make_model(cfg, env, seed=seed)
        for p in (f"{lg}/ppo_train_{tag}.csv", f"{lg}/ppo_updates_{tag}.csv"):
            if os.path.exists(p):
                os.remove(p)
    cb = _LogCallback(f"{lg}/ppo_train_{tag}.csv", f"{lg}/ppo_updates_{tag}.csv", first_episode=state.get("episodes", 0))
    pending = sorted(m for m in set(milestones) if str(m) not in state["milestones"])
    t0 = time.time()
    while model.num_timesteps < cfg.steps:
        model.learn(cfg.n_steps, callback=cb, reset_num_timesteps=False, use_masking=cfg.use_masking,
                    progress_bar=False)
        while pending and model.num_timesteps >= pending[0]:       # first update boundary at/after the milestone
            m = pending.pop(0)
            save_model(model, f"{ck}/ppo_{tag}_step{m}.zip")
            state["milestones"][str(m)] = int(model.num_timesteps)
        state.update(timesteps=int(model.num_timesteps), episodes=int(cb.episode),
                     wall_seconds=state["wall_seconds"] + 0.0)
        if time_budget is not None and time.time() - t0 > time_budget and model.num_timesteps < cfg.steps:
            break
    state["wall_seconds"] += time.time() - t0
    state["timesteps"], state["episodes"] = int(model.num_timesteps), int(cb.episode)
    if model.num_timesteps >= cfg.steps:
        save_model(model, f"{ck}/ppo_{tag}_final.zip")
        state["done"] = True
    save_model(model, latest)
    json.dump(state, open(state_p, "w"), indent=2)
    if verbose:
        print(f"[PPO {tag}] {state['timesteps']} steps, done={state['done']}, {state['wall_seconds']:.0f}s", flush=True)
    return state
