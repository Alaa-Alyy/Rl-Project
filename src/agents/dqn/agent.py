"""Double DQN with action masking and reward-decomposed Q-heads (RL technique #1).

    agent = DoubleDQNAgent(env)
    agent.learn(100_000)                                   # trains on the 500 train-student seeds
    action, _ = agent.predict(obs, action_masks=mask)      # SB3-style signature
    agent.save("ckpt.pt"); agent = DoubleDQNAgent.load("ckpt.pt")

Double DQN: the ONLINE net picks the next action (masked), the TARGET net evaluates it.
Every head h is trained on its own reward component r_h with that same action, so
sum_h Q_h is an ordinary Double-DQN estimate of the total return.
"""
from __future__ import annotations

import csv
import os
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from src.environment import MainLearningEnv, student_seeds
from . import HEAD_NAMES, reward_vector
from .buffer import NStepAccumulator, ReplayBuffer
from .network import DecomposedQNetwork


class DoubleDQNAgent:
    def __init__(self, env: Optional[MainLearningEnv] = None, obs_dim: int = 63, n_actions: int = 80,
                 gamma: float = 0.95, lr: float = 5e-4, buffer_size: int = 100_000, batch_size: int = 128,
                 learning_starts: int = 2_000, train_freq: int = 1, target_update_interval: int = 1_000,
                 eps_start: float = 1.0, eps_end: float = 0.05, eps_fraction: float = 0.4,
                 hidden=(256, 256), reward_scale: float = 0.1, grad_clip: float = 1.0, n_step: int = 3, tau: float = 0.005,
                 seed: int = 0, device: str = "auto"):
        if env is not None:
            obs_dim, n_actions, gamma = env.obs_dim, env.n_actions, env.gamma
        self.env = env
        self.obs_dim, self.n_actions, self.gamma = obs_dim, n_actions, gamma
        self.n_heads = len(HEAD_NAMES)
        self.cfg = dict(lr=lr, buffer_size=buffer_size, batch_size=batch_size, learning_starts=learning_starts,
                        train_freq=train_freq, target_update_interval=target_update_interval,
                        eps_start=eps_start, eps_end=eps_end, eps_fraction=eps_fraction, hidden=tuple(hidden),
                        reward_scale=reward_scale, grad_clip=grad_clip, n_step=n_step, tau=tau, seed=seed)
        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available()
                                   else ("cpu" if device == "auto" else device))
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.q_net = DecomposedQNetwork(obs_dim, n_actions, self.n_heads, hidden).to(self.device)
        self.target_net = DecomposedQNetwork(obs_dim, n_actions, self.n_heads, hidden).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()
        self.optim = torch.optim.Adam(self.q_net.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size, obs_dim, n_actions, self.n_heads, seed)
        self.num_timesteps = 0

    # ------------------------------------------------------------------ acting
    def _t(self, x, dtype=torch.float32):
        return torch.as_tensor(np.asarray(x), dtype=dtype, device=self.device)

    @torch.no_grad()
    def q_values(self, obs, action_masks=None) -> np.ndarray:
        """Total Q for one obs (n_actions,); masked actions are -inf."""
        q = self.q_net(self._t(obs).unsqueeze(0))[0]
        if action_masks is not None:
            q = q.masked_fill(~self._t(action_masks, torch.bool), float("-inf"))
        return q.cpu().numpy()

    @torch.no_grad()
    def q_head_values(self, obs) -> Dict[str, np.ndarray]:
        """{head name: Q_h(s, .)}, each (n_actions,). Used by the Explanation Agent."""
        q = self.q_net.head_q(self._t(obs).unsqueeze(0))[0].cpu().numpy()
        return {name: q[i] for i, name in enumerate(HEAD_NAMES)}

    def predict(self, obs, action_masks=None, deterministic: bool = True) -> Tuple[int, None]:
        """Greedy masked action (SB3-style return value: (action, state))."""
        if not deterministic and self.rng.random() < self.cfg["eps_end"]:
            valid = np.flatnonzero(action_masks) if action_masks is not None else np.arange(self.n_actions)
            return int(self.rng.choice(valid)), None
        return int(np.argmax(self.q_values(obs, action_masks))), None

    def _epsilon(self, step: int, total: int) -> float:
        frac = min(1.0, step / max(1.0, self.cfg["eps_fraction"] * total))
        return self.cfg["eps_start"] + frac * (self.cfg["eps_end"] - self.cfg["eps_start"])

    # ---------------------------------------------------------------- learning
    def prefill(self, policy, env=None, episodes: int = 300, seeds=None) -> int:
        """Warm start: store n-step transitions from a heuristic `policy` (e.g. RuleBasedPolicy).
        Uses train-student seeds, does not count toward num_timesteps. Returns #transitions."""
        env = env or self.env
        seeds = seeds or student_seeds("train")
        n0 = len(self.buffer)
        for ep in range(episodes):
            obs, info = env.reset(seed=int(seeds[ep % len(seeds)]))
            policy.reset()
            acc = NStepAccumulator(self.cfg["n_step"], self.gamma)
            while True:
                a = int(policy.predict(obs, info["action_mask"]))
                nobs, r, terminated, truncated, info = env.step(a)
                for tr in acc.push(obs, a, reward_vector(info), nobs, terminated, info["action_mask"]):
                    self.buffer.add(*tr)
                obs = nobs
                if terminated or truncated:
                    break
            for tr in acc.flush():
                self.buffer.add(*tr)
        return len(self.buffer) - n0

    def _update(self) -> float:
        b = self.buffer.sample(self.cfg["batch_size"])
        obs, nxt = self._t(b["obs"]), self._t(b["next_obs"])
        act = self._t(b["action"], torch.long)
        rew = self._t(b["reward"]) * self.cfg["reward_scale"]
        done = self._t(b["done"])
        disc = self._t(b["discount"])
        nmask = self._t(b["next_mask"], torch.bool)
        H = self.n_heads
        with torch.no_grad():
            q_online_next = self.q_net(nxt).masked_fill(~nmask, float("-inf"))
            a_star = q_online_next.argmax(dim=1)                                   # online picks (masked)
            q_tgt_next = self.target_net.head_q(nxt)                               # target evaluates, (B,H,A)
            nxt_val = q_tgt_next.gather(2, a_star.view(-1, 1, 1).expand(-1, H, 1)).squeeze(2)
            target = rew + (disc * (1.0 - done)).unsqueeze(1) * nxt_val            # (B,H), n-step bootstrap
        q_sa = self.q_net.head_q(obs).gather(2, act.view(-1, 1, 1).expand(-1, H, 1)).squeeze(2)
        loss = F.smooth_l1_loss(q_sa, target)
        self.optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), self.cfg["grad_clip"])
        self.optim.step()
        tau = self.cfg["tau"]
        if tau:                                                                    # Polyak (soft) target update
            with torch.no_grad():
                for tp, p in zip(self.target_net.parameters(), self.q_net.parameters()):
                    tp.mul_(1.0 - tau).add_(p, alpha=tau)
        return float(loss.item())

    def learn(self, total_timesteps: int, env: Optional[MainLearningEnv] = None,
              log_path: Optional[str] = None, seeds=None, verbose: int = 1) -> "DoubleDQNAgent":
        """Train for `total_timesteps` env steps. Each episode is a new simulated student
        (seeds cycle through the 500 train-student seeds). Writes one CSV row per episode."""
        env = env or self.env
        if env is None:
            raise ValueError("pass an env to the constructor or to learn()")
        seeds = seeds or student_seeds("train")
        writer, fh = None, None
        if log_path:
            os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
            fh = open(log_path, "w", newline="")
            writer = csv.writer(fh)
            writer.writerow(["episode", "timesteps", "epsilon", "reward", "mastery_gain_assessed",
                             "prereq_violation_rate", "steps", "mean_est_mastery", "loss"])
        start, ep, loss, t0 = self.num_timesteps, 0, float("nan"), time.time()
        done_steps = 0
        while done_steps < total_timesteps:
            obs, info = env.reset(seed=int(seeds[ep % len(seeds)]))
            mask = info["action_mask"]
            ep_r = ep_gain = ep_viol = 0.0
            acc = NStepAccumulator(self.cfg["n_step"], self.gamma)
            n = 0
            while True:
                eps = self._epsilon(done_steps, total_timesteps)
                if self.rng.random() < eps:
                    action = int(self.rng.choice(np.flatnonzero(mask)))
                else:
                    action = int(np.argmax(self.q_values(obs, mask)))
                nobs, r, terminated, truncated, info = env.step(action)
                for tr in acc.push(obs, action, reward_vector(info), nobs, terminated, info["action_mask"]):
                    self.buffer.add(*tr)
                obs, mask = nobs, info["action_mask"]
                done_steps += 1
                self.num_timesteps += 1
                n += 1
                ep_r += r
                ep_gain += info["reward_components"]["delta_mastery"]
                ep_viol += float(info["prereq_violation"])
                if len(self.buffer) >= self.cfg["learning_starts"]:
                    if self.num_timesteps % self.cfg["train_freq"] == 0:
                        loss = self._update()
                    if not self.cfg["tau"] and self.num_timesteps % self.cfg["target_update_interval"] == 0:
                        self.target_net.load_state_dict(self.q_net.state_dict())
                if terminated or truncated or done_steps >= total_timesteps:
                    break
            for tr in acc.flush():          # time-limit / budget end: store leftovers (they bootstrap)
                self.buffer.add(*tr)
            ep += 1
            if writer:
                writer.writerow([ep, self.num_timesteps, round(eps, 4), round(ep_r, 4), round(ep_gain, 4),
                                 round(ep_viol / n, 4), n, round(float(info["estimated_mastery"].mean()), 4),
                                 round(loss, 5)])
            if verbose and ep % 50 == 0:
                print(f"[DQN] ep {ep:4d} | steps {self.num_timesteps:7d} | eps {eps:.2f} | "
                      f"reward {ep_r:7.2f} | loss {loss:.4f} | {time.time() - t0:.0f}s", flush=True)
        if fh:
            fh.close()
        return self

    # ------------------------------------------------------------------ io
    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({"state_dict": self.q_net.state_dict(), "obs_dim": self.obs_dim, "n_actions": self.n_actions,
                    "gamma": self.gamma, "cfg": self.cfg, "num_timesteps": self.num_timesteps}, path)

    @classmethod
    def load(cls, path: str, env: Optional[MainLearningEnv] = None, device: str = "auto") -> "DoubleDQNAgent":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        c = ck["cfg"]
        agent = cls(env=None, obs_dim=ck["obs_dim"], n_actions=ck["n_actions"], gamma=ck["gamma"], device=device,
                    **{k: v for k, v in c.items() if k != "seed"}, seed=c["seed"])
        agent.q_net.load_state_dict(ck["state_dict"])
        agent.target_net.load_state_dict(ck["state_dict"])
        agent.num_timesteps, agent.env = ck.get("num_timesteps", 0), env
        return agent
