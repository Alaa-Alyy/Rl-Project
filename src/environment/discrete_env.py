"""Generic discrete-mastery student MDP with an exact, enumerable model.

Exact-model core of the 5-topic StudentEnv. ONE function,
``_enumerate_outcomes(s, a)``, lists every stochastic outcome of a
state-action pair. ``step()`` samples from that list and ``get_model()``
aggregates it into P[s, a, s'] and R[s, a, s'], so DP and Monte Carlo always
see exactly the same MDP.

Dynamics of action (topic k, difficulty d) in state s (levels l_1..l_N):
  * practised topic k (if l_k < L-1) rises one level with probability
        p_up = min(max_p, learn_rate * eff(l_k, d) * prereq_factor(k))
        eff  = exp(-mismatch_sensitivity * (d - ideal(l_k) - challenge_offset)^2)
        prereq_factor = 1 if every prerequisite >= prereq_level else prereq_block_factor
  * every OTHER topic at level >= 1 independently drops one level with
    probability forget_rate (forgetting; the practised topic is refreshed).
  * reward of an outcome:
        + level_gain * levels gained - level_loss * levels lost - step_cost
        - mismatch * 1[d outside {ideal, ideal+1}] - prereq * 1[prerequisite unmet]
        + completion * 1[next state is the terminal state]
  * the terminal state (all topics at the top level) is absorbing with reward 0.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, replace
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .config import TabularEnvConfig, TabularRewardConfig, load_per_skill_params
from .curriculum import Curriculum
from .encoding import (DIFFICULTIES, LEVEL_NAMES, encode_state, encode_tabular_action,
                       validate_action_id)
from .profiles import resolve_tabular_profile


@dataclass(frozen=True)
class Outcome:
    prob: float
    next_state: int
    reward: float
    levels_gained: int
    levels_lost: int
    mismatch: bool
    prereq_violation: bool


def aggregate_outcomes(outcomes: Sequence[Outcome]) -> Dict[int, Tuple[float, float]]:
    """Merge outcomes that lead to the same next state.

    Returns {next_state: (total_probability, conditional_expected_reward)} where
    the conditional expected reward is sum_i p_i r_i / sum_i p_i over the merged
    outcomes, i.e. R(s, a, s') = E[r | s, a, s'].
    """
    acc: Dict[int, List[float]] = {}
    for o in outcomes:
        if o.prob <= 0.0:
            continue
        p_r = acc.setdefault(o.next_state, [0.0, 0.0])
        p_r[0] += o.prob
        p_r[1] += o.prob * o.reward
    return {s2: (p, pr / p) for s2, (p, pr) in acc.items()}


class DiscreteStudentEnv:
    """Tabular student simulator for the proposal's 5-topic Q-learning check.

    reset(seed=None) -> state_id
    step(action_id)  -> (next_state, reward, done, info)
    n_states, n_actions, get_model() -> (P, R) each of shape (n_states, n_actions, n_states)
    """

    def __init__(self, curriculum: Curriculum, profile: Union[str, Mapping, None] = "average",
                 config: Optional[TabularEnvConfig] = None, n_levels: int = 3, n_difficulties: int = 3,
                 seed: Optional[int] = None, horizon_range: Tuple[int, int] = (1, 10_000), **overrides):
        cfg = config if config is not None else TabularEnvConfig()
        if overrides:
            rkeys = set(TabularRewardConfig.__dataclass_fields__)
            rw = {k: overrides.pop(k) for k in list(overrides) if k in rkeys}
            if rw:
                cfg = replace(cfg, reward=replace(cfg.reward, **rw))
            cfg = replace(cfg, **overrides)
        lo, hi = horizon_range
        if not lo <= cfg.horizon <= hi:
            raise ValueError(f"horizon {cfg.horizon} outside the allowed range {horizon_range}")
        curriculum.validate()
        self.cfg = cfg
        self.curriculum = curriculum
        self.profile = resolve_tabular_profile(profile)
        # Use calibrated per-skill BKT transition rates when available. The
        # named tabular profiles remain multipliers around the existing average
        # profile, so fast/slow-forgetful behavior is preserved across skills.
        self.per_skill_parameters = load_per_skill_params()
        self._topic_parameters = {
            k: self.per_skill_parameters.get(topic.name)
            for k, topic in enumerate(curriculum.topics)
        }
        average_profile = resolve_tabular_profile("average")
        self._learn_profile_scale = self.profile["learn_rate"] / average_profile["learn_rate"]
        avg_forget = average_profile["forget_rate"]
        self._forget_profile_scale = self.profile["forget_rate"] / avg_forget if avg_forget > 0 else 1.0
        self.calibration_source = (
            "ASSISTments per-skill BKT"
            if all(self._topic_parameters.values()) else "tabular profile fallback for missing skills"
        )
        self.n_topics = curriculum.n_topics
        self.n_levels = n_levels
        self.n_difficulties = n_difficulties
        self.n_states = n_levels ** self.n_topics
        self.n_actions = self.n_topics * n_difficulties
        self.horizon = cfg.horizon
        self.gamma = cfg.gamma
        self.initial_state = 0                                  # every topic Low (beginner)
        self.terminal_state = self.encode_state([n_levels - 1] * self.n_topics)
        self._prereqs = [curriculum.prerequisites(k) for k in range(self.n_topics)]
        self._outcome_cache: Dict[Tuple[int, int], List[Outcome]] = {}
        self._model_cache = None
        self.rng = np.random.default_rng(seed)
        self.state = self.initial_state
        self.t = 0
        self._done = False

    # --------------------------------------------------------------- encoders
    def encode_state(self, levels: Sequence[int]) -> int:
        if len(levels) != self.n_topics:
            raise ValueError(f"expected {self.n_topics} mastery levels, got {len(levels)}")
        return encode_state(levels, self.n_levels)

    def decode_state(self, state_id: int) -> List[int]:
        s = validate_action_id(state_id, self.n_states)
        out = []
        for _ in range(self.n_topics):
            out.append(s % self.n_levels)
            s //= self.n_levels
        return out

    def encode_action(self, topic: int, difficulty: int) -> int:
        return encode_tabular_action(topic, difficulty, self.n_difficulties, self.n_topics)

    def decode_action(self, action_id: int) -> Tuple[int, int]:
        a = validate_action_id(action_id, self.n_actions)
        return a // self.n_difficulties, a % self.n_difficulties

    def describe_state(self, state_id: int) -> str:
        lv = self.decode_state(state_id)
        names = LEVEL_NAMES if self.n_levels == 3 else [str(i) for i in range(self.n_levels)]
        return ", ".join(f"{self.curriculum.names[k]}={names[l]}" for k, l in enumerate(lv))

    def describe_action(self, action_id: int) -> str:
        k, d = self.decode_action(action_id)
        dname = DIFFICULTIES[d] if self.n_difficulties == 3 else str(d)
        return f"{dname} exercise on {self.curriculum.names[k]}"

    def is_terminal(self, state_id: int) -> bool:
        return int(state_id) == self.terminal_state

    # --------------------------------------------------------------- dynamics
    def ideal_difficulty(self, level: int) -> float:
        return level * (self.n_difficulties - 1) / max(1, self.n_levels - 1)

    def is_mismatch(self, level: int, difficulty: int) -> bool:
        """Outside the challenge band {ideal, ideal + 1} (too easy or too hard)."""
        ideal = self.ideal_difficulty(level)
        return difficulty < ideal - 0.5 or difficulty > ideal + 1.5

    def efficiency(self, level: int, difficulty: int) -> float:
        mu = self.profile["mismatch_sensitivity"]
        c = self.profile["challenge_offset"]
        return float(np.exp(-mu * (difficulty - self.ideal_difficulty(level) - c) ** 2))

    def prerequisites_met(self, levels: Sequence[int], topic: int) -> bool:
        return all(levels[j] >= self.cfg.prereq_level for j in self._prereqs[topic])

    def learn_probability(self, levels: Sequence[int], topic: int, difficulty: int) -> float:
        if levels[topic] >= self.n_levels - 1:
            return 0.0
        pre = 1.0 if self.prerequisites_met(levels, topic) else self.cfg.prereq_block_factor
        skill = self._topic_parameters[topic]
        learned_rate = (skill["learn"] * self._learn_profile_scale) if skill else self.profile["learn_rate"]
        p = learned_rate * self.efficiency(levels[topic], difficulty) * pre
        return float(min(self.cfg.max_learn_prob, max(0.0, p)))

    def forget_probability(self, topic: int) -> float:
        """Per-step forgetting probability, calibrated by skill when available.

        Tabular profiles scale each fitted BKT forgetting parameter relative to
        the average profile; this retains profile differences while preserving
        observed skill-to-skill variation. Missing calibration rows fall back
        to the profile's original scalar forgetting rate.
        """
        skill = self._topic_parameters[topic]
        rate = (skill["forget"] * self._forget_profile_scale) if skill else self.profile["forget_rate"]
        return float(min(1.0, max(0.0, rate)))

    def effective_skill_rates(self, topic: int) -> Tuple[float, float]:
        """Return this profile's effective (learn, forget) rates for a topic."""
        if not 0 <= topic < self.n_topics:
            raise ValueError(f"topic {topic} outside 0..{self.n_topics - 1}")
        skill = self._topic_parameters[topic]
        learn = skill["learn"] * self._learn_profile_scale if skill else self.profile["learn_rate"]
        return float(learn), self.forget_probability(topic)

    def _enumerate_outcomes(self, state_id: int, action_id: int) -> List[Outcome]:
        """SINGLE SOURCE OF TRUTH for both step() and get_model()."""
        s = validate_action_id(state_id, self.n_states)
        a = validate_action_id(action_id, self.n_actions)
        key = (s, a)
        if key in self._outcome_cache:
            return self._outcome_cache[key]
        if self.is_terminal(s):
            outs = [Outcome(1.0, s, 0.0, 0, 0, False, False)]
            self._outcome_cache[key] = outs
            return outs
        levels = self.decode_state(s)
        topic, diff = self.decode_action(a)
        rw = self.cfg.reward
        mismatch = self.is_mismatch(levels[topic], diff)
        violation = not self.prerequisites_met(levels, topic)
        # independent per-topic outcome lists: (probability, level change)
        per_topic = []
        for k in range(self.n_topics):
            if k == topic:
                p_up = self.learn_probability(levels, topic, diff)
                per_topic.append([(p_up, +1), (1.0 - p_up, 0)] if p_up > 0 else [(1.0, 0)])
            elif levels[k] >= 1 and self.forget_probability(k) > 0:
                forget = self.forget_probability(k)
                per_topic.append([(forget, -1), (1.0 - forget, 0)])
            else:
                per_topic.append([(1.0, 0)])

        outs = []
        for combo in itertools.product(*per_topic):
            prob = float(np.prod([c[0] for c in combo]))
            if prob <= 0.0:
                continue
            new_levels = [levels[k] + combo[k][1] for k in range(self.n_topics)]
            gained = sum(1 for c in combo if c[1] > 0)
            lost = sum(1 for c in combo if c[1] < 0)
            s2 = self.encode_state(new_levels)
            r = (rw.level_gain * gained - rw.level_loss * lost - rw.step_cost
                 - rw.mismatch * float(mismatch) - rw.prereq * float(violation)
                 + (rw.completion if s2 == self.terminal_state else 0.0))
            outs.append(Outcome(prob, s2, float(r), gained, lost, mismatch, violation))
        self._outcome_cache[key] = outs
        return outs

    def transition_distribution(self, state_id: int, action_id: int) -> Dict[int, Tuple[float, float]]:
        """{next_state: (P(s'|s,a), R(s,a,s'))} for one pair (aggregated)."""
        return aggregate_outcomes(self._enumerate_outcomes(state_id, action_id))

    # --------------------------------------------------------- interface API
    def reset(self, seed: Optional[int] = None, state: Optional[int] = None) -> int:
        """Start an episode. ``state`` (optional) supports exploring starts (Member 3)."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.state = self.initial_state if state is None else validate_action_id(state, self.n_states)
        self.t = 0
        self._done = False
        return self.state

    def step(self, action_id) -> Tuple[int, float, bool, dict]:
        if self._done:
            raise RuntimeError("episode has ended; call reset()")
        a = validate_action_id(action_id, self.n_actions)
        outs = self._enumerate_outcomes(self.state, a)
        probs = np.fromiter((o.prob for o in outs), dtype=float, count=len(outs))
        idx = int(np.searchsorted(np.cumsum(probs), self.rng.random() * probs.sum(), side="right"))
        o = outs[min(idx, len(outs) - 1)]
        prev = self.state
        self.state = o.next_state
        self.t += 1
        terminated = self.is_terminal(self.state)
        truncated = (self.t >= self.horizon) and not terminated
        self._done = terminated or truncated
        topic, diff = self.decode_action(a)
        info = {
            "t": self.t, "terminated": terminated, "truncated": truncated,
            "levels": self.decode_state(self.state), "prev_levels": self.decode_state(prev),
            "topic": topic, "difficulty": diff, "action_description": self.describe_action(a),
            "levels_gained": o.levels_gained, "levels_lost": o.levels_lost,
            "mismatch": o.mismatch, "prereq_violation": o.prereq_violation,
            "learn_probability": self.learn_probability(self.decode_state(prev), topic, diff)
            if not self.is_terminal(prev) else 0.0,
        }
        return self.state, float(o.reward), bool(self._done), info

    def get_model(self) -> Tuple[np.ndarray, np.ndarray]:
        """Exact P[s, a, s'] and R[s, a, s'] (copies) built from _enumerate_outcomes."""
        if self._model_cache is None:
            P = np.zeros((self.n_states, self.n_actions, self.n_states))
            R = np.zeros((self.n_states, self.n_actions, self.n_states))
            for s in range(self.n_states):
                for a in range(self.n_actions):
                    for s2, (p, r) in self.transition_distribution(s, a).items():
                        P[s, a, s2] = p
                        R[s, a, s2] = r
            self._model_cache = (P, R)
        P, R = self._model_cache
        return P.copy(), R.copy()

    def expected_reward(self) -> np.ndarray:
        """r(s, a) = sum_s' P R, shape (n_states, n_actions)."""
        P, R = self.get_model()
        return np.einsum("ijk,ijk->ij", P, R)

    def horizon_info(self) -> dict:
        """Finite-horizon interface for exact DP (see docs/INTERFACE_CONTRACT.md).

        The dynamics are time-homogeneous, so the finite-horizon MDP is the
        same (P, R) used for H stages with V_H = 0 and
        V_t(s) = max_a sum_s' P[s,a,s'] (R[s,a,s'] + gamma V_{t+1}(s')).
        The stationary infinite-horizon solution ignores truncation at H.
        """
        return {"horizon": self.horizon, "gamma": self.gamma, "time_homogeneous": True,
                "terminal_state": self.terminal_state, "initial_state": self.initial_state}
