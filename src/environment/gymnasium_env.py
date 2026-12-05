"""Main Phase One environment: 20 topics x 4 activities, Gymnasium API.

    obs, info = env.reset(seed=0)
    mask = env.action_masks()                 # MaskablePPO / masked Double DQN
    obs, r, terminated, truncated, info = env.step(action)

Observation (compact, default, 3N + 3 = 63 features, all in [0, 1])
    [0,   N)  estimated mastery p_hat_k        (BKT/KT-IDEM, population parameters)
    [N,  2N)  recent accuracy acc_k            (EWMA of answers on topic k; 0.5 = no evidence)
    [2N, 3N)  retention estimate ret_k         exp(-dt_k / stability_k); 0 = never practised.
              This single feature aggregates time since last practice,
              number of successful attempts (they raise stability) and
              forgetting.
    3N        last activity type               0 none, 0.25 lesson, 0.5 easy, 0.75 hard, 1 revision
    3N + 1    session step                     t / horizon
    3N + 2    frustration indicator            min(consecutive wrong answers / 3, 1)

Observation (full, 5N + 6 = 106 features) keeps every raw feature separate:
    p_hat, acc, attempts/10 (clipped), dt/horizon (clipped, 1 = never), ret,
    one-hot last activity (4), step/horizon, frustration.

The hidden true mastery, the hidden assessment and the student parameters are
NEVER placed in the observation; they appear only under ``info["hidden"]``
for evaluation and logging. Because the agent sees an estimate, not the true
state, the environment is a POMDP; the compact observation is an approximate
belief-state summary.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Mapping, Optional, Union

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import MainEnvConfig, RewardWeights, load_population_params, load_per_skill_params
from .curriculum import MAIN_CURRICULUM, Curriculum
from .encoding import ACTIVITIES, N_ACTIVITIES, LESSON, decode_action, describe_action, validate_action_id
from .interface import (AssessmentMessage, BlackboardSnapshot, CurriculumMessage, ExplanationContext,
                        ProgressMessage, RecommendationMessage, StudentEnvMessage)
from .profiles import MAIN_PROFILE_SPECS, PHASE_ONE_PROFILES, make_main_profile, validate_main_profile
from .reward import RewardComponents, challenge_violation, total_reward, weighted_components
from .student_model import (FRUSTRATION_STREAK, HiddenAssessment, KnowledgeTracer, StudentSimulator,
                            sample_student)

ProfileSpec = Union[None, str, Mapping]


class MainLearningEnv(gym.Env):
    """Adaptive learning-path environment (Phase One, N = 20 topics, 80 actions)."""

    metadata = {"render_modes": ["ansi"]}

    def __init__(self, config: Optional[MainEnvConfig] = None, profile: ProfileSpec = None,
                 population: Optional[Mapping] = None, curriculum: Curriculum = MAIN_CURRICULUM,
                 forgetting: bool = True, render_mode: Optional[str] = None, **overrides):
        super().__init__()
        cfg = config if config is not None else MainEnvConfig()
        if overrides:
            reward_keys = set(RewardWeights.__dataclass_fields__)
            rw = {k: overrides.pop(k) for k in list(overrides) if k in reward_keys}
            if rw:
                cfg = replace(cfg, reward=replace(cfg.reward, **rw))
            cfg = replace(cfg, **overrides)
        if cfg.obs_mode not in ("compact", "full"):
            raise ValueError("obs_mode must be 'compact' or 'full'")
        if cfg.invalid_action_mode not in ("penalize", "raise"):
            raise ValueError("invalid_action_mode must be 'penalize' or 'raise'")
        self.cfg = cfg
        self.curriculum = curriculum
        curriculum.validate()
        self.n_topics = curriculum.n_topics
        self.n_actions = self.n_topics * N_ACTIVITIES
        self.horizon = cfg.horizon
        self.gamma = cfg.gamma
        self.population = dict(population) if population is not None else load_population_params()
        self._per_skill = load_per_skill_params()
        self.profile_spec = profile
        self.forgetting = forgetting
        self.render_mode = render_mode

        self.action_space = spaces.Discrete(self.n_actions)
        self.obs_dim = 3 * self.n_topics + 3 if cfg.obs_mode == "compact" else 5 * self.n_topics + 6
        self.observation_space = spaces.Box(0.0, 1.0, shape=(self.obs_dim,), dtype=np.float32)
        self._thresholds = np.array([cfg.prereq_threshold_overrides.get(k, cfg.prereq_threshold)
                                     for k in range(self.n_topics)])
        self.feature_names = self._feature_names()
        self.student = None

    # ------------------------------------------------------------------ setup
    def _feature_names(self) -> List[str]:
        n = self.curriculum.names
        if self.cfg.obs_mode == "compact":
            return ([f"mastery_est[{x}]" for x in n] + [f"recent_acc[{x}]" for x in n] +
                    [f"retention[{x}]" for x in n] + ["last_activity", "session_step", "frustration"])
        return ([f"mastery_est[{x}]" for x in n] + [f"recent_acc[{x}]" for x in n] +
                [f"attempts[{x}]" for x in n] + [f"time_since[{x}]" for x in n] +
                [f"retention[{x}]" for x in n] + [f"last_is_{a.split()[0].lower()}" for a in ACTIVITIES] +
                ["session_step", "frustration"])

    def _resolve_profile(self, spec: ProfileSpec, rng: np.random.Generator) -> Dict:
        if spec is None:                         # randomised Phase One population
            mix = self.cfg.profile_mix or {name: 1.0 for name in PHASE_ONE_PROFILES}
            names = list(mix)
            w = np.array([mix[k] for k in names], dtype=float)
            name = names[int(rng.choice(len(names), p=w / w.sum()))]
            return make_main_profile(name, self.population)
        if isinstance(spec, str):
            return make_main_profile(spec, self.population)
        return validate_main_profile(spec)

    # ------------------------------------------------------------ Gym API
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        streams = np.random.SeedSequence(int(self.np_random.integers(2 ** 63))).spawn(3)
        self._rng_profile, self._rng_dyn, self._rng_assess = (np.random.default_rng(s) for s in streams)
        spec = (options or {}).get("profile", self.profile_spec)
        profile = self._resolve_profile(spec, self._rng_profile)
        randomize = bool(profile.get("randomize", self.cfg.randomize_profile))
        params = sample_student(profile, self.n_topics, self._rng_profile, randomize=randomize)
        prereqs = [t.prerequisites for t in self.curriculum.topics]
        scale = float(self.population.get("difficulty_scale", 1.0))
        self.student = StudentSimulator(params, self.curriculum.difficulties(), prereqs, scale,
                                        self.cfg.success_band, forgetting=self.forgetting)
        self.tracer = KnowledgeTracer(self.n_topics, self.population, self.curriculum.difficulties(),
                                      prereqs, scale, self.cfg.success_band,
                                      topic_names=self.curriculum.names,
                                      per_topic_params=self._per_skill,
                                      initial_mastery_prior=self.cfg.tracer_initial_mastery_prior)
        if not self.forgetting:
            self.tracer.forget_k.fill(0.0)
        self.assessment = HiddenAssessment(self.cfg.assessment_mode, self.cfg.assessment_items, self._rng_assess)
        self.assessed = self.assessment.assess(self.student.mastery)
        self.initial_true_mastery = self.student.mastery.copy()
        self.bonus_paid = np.zeros(self.n_topics, dtype=bool)
        self.accuracy = np.full(self.n_topics, 0.5)
        self.attempts = np.zeros(self.n_topics, dtype=int)
        self.last_activity = -1
        self.t = 0
        self.history: List[dict] = []
        self._mastery_history: List[float] = [float(self.tracer.p.mean())]
        info = self._base_info()
        info["profile"] = params.as_dict()
        return self._observation(), info

    def step(self, action):
        if self.student is None:
            raise RuntimeError("call reset() before step()")
        a = validate_action_id(action, self.n_actions)          # out of range -> ValueError
        topic, activity = decode_action(a, self.n_topics)
        mask = self.action_masks()
        was_valid = bool(mask[a])
        if not was_valid and self.cfg.invalid_action_mode == "raise":
            raise ValueError(f"action {a} ({describe_action(a, self.curriculum.names)}) is masked: "
                             f"unmet prerequisites {self.unmet_prerequisites(topic)}")

        pred_p = self.tracer.predicted_p_success(topic, activity)
        out = self.student.step(topic, activity, self._rng_dyn)

        # observable bookkeeping
        self.tracer.update(topic, activity, out.correct)
        if out.correct is not None:
            w = self.cfg.accuracy_ewma
            self.accuracy[topic] = (1 - w) * self.accuracy[topic] + w * float(out.correct)
            self.attempts[topic] += 1          # lessons are not graded attempts
        self.last_activity = activity
        self.t += 1

        # hidden assessment and reward
        new_assessed = self.assessment.assess(self.student.mastery)
        delta = float(np.sum(new_assessed - self.assessed))
        thr = self.cfg.mastery_threshold
        # Confirm the threshold with the expected hidden score. A noisy quiz
        # can cross it even when there has been no learning.
        meets_mastery = self.student.mastery >= thr
        if self.cfg.bonus_once_per_topic:
            newly = meets_mastery & ~self.bonus_paid
            bonus = float(newly.sum())
            self.bonus_paid |= newly
        else:  # literal Phase One indicator on the practised topic (farmable; for ablation only)
            bonus = float(meets_mastery[topic])
        comps = RewardComponents(
            delta_mastery=delta,
            mastery_bonus=bonus,
            time_cost=out.time_cost,
            challenge_violation=challenge_violation(out.p_success, self.cfg.success_band),
            prereq_violation=float(not was_valid),
        )
        reward = total_reward(comps, self.cfg.reward)
        self.assessed = new_assessed

        terminated = self.student.all_mastered(thr)
        truncated = (self.t >= self.horizon) and not terminated
        info = self._base_info()
        info.update({
            "action_id": a, "topic": topic, "activity": activity,
            "action_description": describe_action(a, self.curriculum.names),
            "was_valid": was_valid, "prereq_violation": not was_valid,
            "correct": out.correct, "time_spent_minutes": out.minutes,
            "predicted_p_success": pred_p, "frustrated": out.frustrated,
            "reward_components": comps.as_dict(),
            "weighted_components": weighted_components(comps, self.cfg.reward),
            "terminated_reason": "all_mastered" if terminated else ("horizon" if truncated else None),
            "hidden": {  # evaluation / logging only. NEVER feed to a policy.
                "true_mastery": self.student.mastery.copy(),
                "assessed_mastery": new_assessed.copy(),
                "true_p_success": out.p_success,
                "learned": out.learned, "learn_prob": out.learn_prob,
                "forgotten_topics": out.forgotten_topics,
                "challenge_factor": out.challenge_factor, "prereq_factor": out.prereq_factor,
            },
        })
        self._mastery_history.append(float(self.tracer.p.mean()))
        info["alerts"] = self._alerts()
        self.history.append({"t": self.t, "action": a, "reward": reward, "correct": out.correct})
        return self._observation(), float(reward), bool(terminated), bool(truncated), info

    # ------------------------------------------------------------ masking
    def action_masks(self) -> np.ndarray:
        """Boolean mask of length 80 (sb3-contrib MaskablePPO calls this method)."""
        topic_ok = np.array([self.topic_unlocked(k) for k in range(self.n_topics)])
        mask = np.repeat(topic_ok, N_ACTIVITIES)
        assert mask.any(), "root topics have no prerequisites, so at least one action is always valid"
        return mask

    def topic_unlocked(self, topic: int) -> bool:
        return not self.unmet_prerequisites(topic)

    def unmet_prerequisites(self, topic: int) -> List[int]:
        thr = self._thresholds[topic]
        return [j for j in self.curriculum.prerequisites(topic) if self.tracer.p[j] < thr]

    # -------------------------------------------------------- observation
    def _observation(self) -> np.ndarray:
        n, h = self.n_topics, self.horizon
        p_hat = self.tracer.p
        ret = self.tracer.retention()
        frustration = min(self.student.consecutive_failures / FRUSTRATION_STREAK, 1.0)
        if self.cfg.obs_mode == "compact":
            last = 0.0 if self.last_activity < 0 else (self.last_activity + 1) / N_ACTIVITIES
            obs = np.concatenate([p_hat, self.accuracy, ret, [last, self.t / h, frustration]])
        else:
            practised = self.tracer.last_practice >= 0
            dt = np.where(practised, (self.tracer.t - self.tracer.last_practice) / h, 1.0)
            onehot = np.zeros(N_ACTIVITIES)
            if self.last_activity >= 0:
                onehot[self.last_activity] = 1.0
            obs = np.concatenate([p_hat, self.accuracy, np.minimum(self.attempts / 10.0, 1.0),
                                  np.minimum(dt, 1.0), ret, onehot, [self.t / h, frustration]])
        obs = np.clip(obs, 0.0, 1.0).astype(np.float32)
        return obs

    def validate_observation(self, obs: np.ndarray) -> None:
        if obs.shape != (self.obs_dim,):
            raise ValueError(f"observation shape {obs.shape} != ({self.obs_dim},)")
        if not np.all(np.isfinite(obs)) or obs.min() < 0.0 or obs.max() > 1.0:
            raise ValueError("observation outside [0, 1] or not finite")

    # -------------------------------------------------------------- info
    def _base_info(self) -> dict:
        mask = self.action_masks()
        return {
            "step": self.t,
            "action_mask": mask,
            "valid_action_count": int(mask.sum()),
            "estimated_mastery": self.tracer.p.copy(),
            "recent_accuracy": self.accuracy.copy(),
            "attempts": self.attempts.copy(),
            "retention": self.tracer.retention(),
        }

    def _alerts(self) -> List[str]:
        alerts = []
        if len(self._mastery_history) > 5 and self._mastery_history[-1] - self._mastery_history[-6] < 0.005:
            alerts.append("stagnation: estimated mastery gained < 0.005 over the last 5 steps")
        ret = self.tracer.retention()
        fading = [k for k in range(self.n_topics) if self.tracer.p[k] >= 0.6 and 0 < ret[k] < 0.5]
        if fading:
            alerts.append("forgetting risk on topics " + ", ".join(self.curriculum.names[k] for k in fading))
        if self.student.consecutive_failures >= FRUSTRATION_STREAK:
            alerts.append(f"frustration: {self.student.consecutive_failures} wrong answers in a row")
        return alerts

    def blackboard(self, info: dict, reward: float = 0.0) -> BlackboardSnapshot:
        """Typed snapshot for the shared-blackboard multi-agent pipeline (Phase One, page 3)."""
        topic = int(info.get("topic", 0))
        activity = int(info.get("activity", LESSON))
        mask = info["action_mask"]
        names = self.curriculum.names
        pre = list(self.curriculum.prerequisites(topic))
        gaps = [k for k in range(self.n_topics)
                if self.tracer.p[k] < self._thresholds[k] and self.curriculum.dependents(k)]
        locked = {k: self.unmet_prerequisites(k) for k in range(self.n_topics) if not self.topic_unlocked(k)}
        return BlackboardSnapshot(
            step=self.t,
            student=StudentEnvMessage(topic, activity, info.get("correct"), float(info.get("time_spent_minutes", 0.0))),
            assessment=AssessmentMessage(self.tracer.p.round(4).tolist(), self.accuracy.round(4).tolist(),
                                         self.attempts.tolist(), gaps),
            curriculum=CurriculumMessage(mask.tolist(), sorted({int(a) // N_ACTIVITIES for a in np.flatnonzero(mask)}),
                                         locked, float(self.cfg.prereq_threshold)),
            recommendation=RecommendationMessage(int(info.get("action_id", -1)), info.get("action_description", ""),
                                                 bool(info.get("was_valid", True))),
            progress=ProgressMessage(float(reward), info.get("reward_components", {}),
                                     info.get("weighted_components", {}), info.get("alerts", [])),
            explanation=ExplanationContext(names[topic], ACTIVITIES[activity], float(self.tracer.p[topic]),
                                           [names[j] for j in pre], [float(self.tracer.p[j]) for j in pre],
                                           [names[d] for d in self.curriculum.dependents(topic)],
                                           info.get("predicted_p_success")),
        )

    def describe_action(self, action_id: int) -> str:
        return describe_action(action_id, self.curriculum.names)

    def render(self):
        if self.student is None:
            return ""
        lines = [f"step {self.t}/{self.horizon}"]
        for k, name in enumerate(self.curriculum.names):
            bar = "#" * int(round(self.tracer.p[k] * 20))
            lines.append(f"{k:2d} {name:<28} est {self.tracer.p[k]:.2f} {bar}")
        return "\n".join(lines)

