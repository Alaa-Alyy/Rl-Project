"""Environment helpers for Member 4 (all thin subclasses/wrappers of Member 1's MainLearningEnv).

* ``PPOTrainingEnv``  - Gymnasium wrapper used for training: cycles the 500 TRAIN student seeds exactly like
                        Member 3's DQN loop, exposes ``action_masks()`` for MaskablePPO and accumulates
                        per-episode statistics in ``info["episode_stats"]``.  It never forwards
                        ``info["hidden"]`` anywhere except the (unchanged) info dict.
* ``RecordingEnv``    - MainLearningEnv subclass that additionally counts revisions, forgetting events and
                        true-mastery peaks.  Used ONLY for scoring (extra ablation metrics).
* ``MiscalibratedEnv``- MainLearningEnv subclass that separates SIMULATOR parameters (the true student) from
                        TRACER parameters (the agent's belief model) so BKT miscalibration can be studied.
"""
from __future__ import annotations

from typing import Dict, Mapping, Optional

import gymnasium as gym
import numpy as np

from src.environment import MainLearningEnv, student_seeds
from src.environment.encoding import REVISION

PROB_KEYS = ("prior", "learn", "guess", "slip", "forget")


class PPOTrainingEnv(gym.Wrapper):
    """Training wrapper. One episode = one simulated student (train seeds cycle, as in the DQN loop)."""

    def __init__(self, env: MainLearningEnv, seeds=None, seed_offset: int = 0):
        super().__init__(env)
        self._seeds = list(seeds) if seeds is not None else student_seeds("train")
        self._episode = int(seed_offset)
        self._reset_stats()

    def _reset_stats(self):
        self._ret = self._gain = self._viol = 0.0
        self._n = 0

    @property
    def base(self) -> MainLearningEnv:
        return self.env.unwrapped

    def action_masks(self) -> np.ndarray:
        """Called by MaskablePPO (through the vec env). Always the environment's TRUE mask."""
        return self.base.action_masks()

    def reset(self, *, seed=None, options=None):
        if seed is None:
            seed = int(self._seeds[self._episode % len(self._seeds)])
            self._episode += 1
        self._reset_stats()
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        obs, r, terminated, truncated, info = self.env.step(int(action))
        self._ret += r
        self._gain += info["reward_components"]["delta_mastery"]
        self._viol += float(info["prereq_violation"])
        self._n += 1
        if terminated or truncated:
            info = dict(info)
            info["episode_stats"] = {"reward": self._ret, "assessed_gain": self._gain,
                                     "prereq_violation_rate": self._viol / max(self._n, 1), "steps": self._n}
        return obs, r, terminated, truncated, info


class RecordingEnv(MainLearningEnv):
    """MainLearningEnv + extra evaluation counters (never visible to a policy)."""

    def reset(self, *args, **kwargs):
        out = super().reset(*args, **kwargs)
        self.rec = {"revisions": 0, "forgetting_events": 0, "steps": 0,
                    "peak": self.student.mastery.copy(), "final": self.student.mastery.copy(),
                    "estimated_final": self.tracer.p.copy()}
        return out

    def step(self, action):
        out = super().step(action)
        info = out[-1]
        r = self.rec
        r["steps"] += 1
        r["revisions"] += int(info["activity"] == REVISION)
        r["forgetting_events"] += len(info["hidden"]["forgotten_topics"])
        r["peak"] = np.maximum(r["peak"], info["hidden"]["true_mastery"])
        r["final"] = info["hidden"]["true_mastery"].copy()
        return out

    def extra_metrics(self) -> Dict[str, float]:
        r = self.rec
        n = max(r["steps"], 1)
        return {
            "revision_frequency": r["revisions"] / n,
            "forgetting_events": float(r["forgetting_events"]),
            "retention_ratio": float(r["final"].sum() / max(r["peak"].sum(), 1e-9)),
            "final_mastery": float(r["final"].mean()),
        }


def perturb_params(params: Mapping[str, float], scale: Optional[Mapping[str, float]]) -> Dict[str, float]:
    """Multiply the BKT probabilities in ``params`` by (1 + scale[key]); clip to valid probabilities."""
    out = dict(params)
    for k, rel in (scale or {}).items():
        if k not in PROB_KEYS:
            raise KeyError(f"unknown BKT key {k!r}; use one of {PROB_KEYS}")
        if k in out:
            out[k] = float(np.clip(float(out[k]) * (1.0 + rel), 1e-3, 0.95))
    return out


class MiscalibratedEnv(MainLearningEnv):
    """Separates the true student (SIMULATOR) from the agent's belief model (TRACER).

    ``sim_scale``    relative change (+0.2 = +20 %) of the population BKT parameters that GENERATE the
                     simulated students (learn, forget, guess, slip, prior).
    ``tracer_scale`` relative change of the parameters the KnowledgeTracer (the agent's state estimator and the
                     action mask) USES: population values, per-skill calibrated values and the continuous
                     ``tracer_initial_mastery_prior``.
    Calibration files are never modified: everything is an in-memory override of copies.
    """

    def __init__(self, *args, sim_scale=None, tracer_scale=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._nominal_pop = dict(self.population)
        self._nominal_skill = {k: dict(v) for k, v in self._per_skill.items()}
        self._sim_pop = perturb_params(self._nominal_pop, sim_scale)
        self._tracer_pop = perturb_params(self._nominal_pop, tracer_scale)
        self._tracer_skill = {k: perturb_params(v, tracer_scale) for k, v in self._nominal_skill.items()}
        self._tracer_prior = float(np.clip(self.cfg.tracer_initial_mastery_prior * (1 + (tracer_scale or {}).get("prior", 0.0)),
                                           1e-3, 0.95))
        self.sim_scale, self.tracer_scale = dict(sim_scale or {}), dict(tracer_scale or {})

    def _resolve_profile(self, spec, rng):
        saved = self.population
        self.population = self._sim_pop            # the TRUE student is generated from the simulator parameters
        try:
            return super()._resolve_profile(spec, rng)
        finally:
            self.population = saved

    def reset(self, *args, **kwargs):
        saved = (self.population, self._per_skill, self.cfg)
        from dataclasses import replace
        self.population, self._per_skill = self._tracer_pop, self._tracer_skill
        self.cfg = replace(self.cfg, tracer_initial_mastery_prior=self._tracer_prior)
        try:
            return super().reset(*args, **kwargs)
        finally:
            self.population, self._per_skill, self.cfg = saved
