"""Idea 19 tabular MDP: 4 topics, 3 mastery levels (81 states), 12 actions."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Union
import numpy as np

TOPICS: Tuple[str, ...] = ("Variables", "Loops", "Functions", "Recursion")
LEVELS: Tuple[str, ...] = ("Low", "Medium", "High")
DIFFICULTIES: Tuple[str, ...] = ("Easy", "Medium", "Hard")

PROFILES: Dict[str, Dict[str, float]] = {
    "fast": {"learn_rate": 0.85, "forget_rate": 0.0, "mismatch_sensitivity": 0.8},
    "average": {"learn_rate": 0.65, "forget_rate": 0.02, "mismatch_sensitivity": 1.0},
    "slow_forgetful": {"learn_rate": 0.45, "forget_rate": 0.08, "mismatch_sensitivity": 1.25},
}


def encode_state(levels: Tuple[int, int, int, int] | List[int]) -> int:
    """Encode 4 mastery levels (each 0..2) into integer state_id 0..80."""
    s = 0
    for i, lv in enumerate(levels):
        s += int(lv) * (3 ** i)
    return s


def decode_state(state_id: int) -> Tuple[int, int, int, int]:
    """Decode integer state_id 0..80 into 4 mastery levels (Low=0, Med=1, High=2)."""
    levels = []
    x = int(state_id)
    for _ in range(4):
        levels.append(x % 3)
        x //= 3
    return (levels[0], levels[1], levels[2], levels[3])


def encode_action(topic: int, difficulty: int) -> int:
    """Encode (topic 0..3, difficulty 0..2) into action_id 0..11."""
    return int(topic) * 3 + int(difficulty)


def decode_action(action_id: int) -> Tuple[int, int]:
    """Decode action_id 0..11 into (topic 0..3, difficulty 0..2)."""
    return int(action_id) // 3, int(action_id) % 3


def action_label(action_id: int) -> str:
    t, d = decode_action(action_id)
    return f"{TOPICS[t]} ({DIFFICULTIES[d]})"


class Idea19StudentEnv:
    """81-state, 12-action stochastic student simulator with exact (P, R) export."""

    n_states: int = 81
    n_actions: int = 12
    terminal_state: int = 80

    def __init__(
        self,
        profile: Union[str, Dict[str, float]] = "average",
        horizon: int = 40,
        gamma: float = 0.95,
        seed: Optional[int] = None,
    ):
        if isinstance(profile, str):
            if profile not in PROFILES:
                raise ValueError(f"Unknown profile {profile!r}; choose from {list(PROFILES)}")
            self.profile_name = profile
            self.profile = dict(PROFILES[profile])
        else:
            self.profile_name = "custom"
            self.profile = dict(profile)

        self.horizon = int(horizon)
        self.gamma = float(gamma)
        self.rng = np.random.default_rng(seed)
        self.state: int = 0
        self.steps: int = 0

    def reset(self, seed: Optional[int] = None) -> int:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.state = 0
        self.steps = 0
        return self.state

    def _transition_dist(self, s: int, a: int) -> List[Tuple[int, float, float]]:
        """Return list of (next_state, prob, reward) from state s and action a."""
        if s == self.terminal_state:
            return [(self.terminal_state, 1.0, 0.0)]

        levels = list(decode_state(s))
        topic, diff = decode_action(a)
        cur_lv = levels[topic]

        prereq_met = topic == 0 or levels[topic - 1] >= 1
        mismatch = (diff != cur_lv) or (not prereq_met) or (cur_lv == 2)

        base_learn = self.profile["learn_rate"]
        forget_p = self.profile["forget_rate"]
        sens = self.profile["mismatch_sensitivity"]

        if cur_lv == 2:
            p_up = 0.0
        else:
            if diff == cur_lv:
                p_up = base_learn
            elif abs(diff - cur_lv) == 1:
                p_up = base_learn * 0.45
            else:
                p_up = base_learn * 0.15
            if not prereq_met:
                p_up *= 0.25

        p_up = float(np.clip(p_up, 0.0, 0.95))

        # Small forgetting probability on another mastered/medium topic if slow_forgetful
        p_down = float(np.clip(forget_p * (1.2 if mismatch else 0.5), 0.0, 0.25)) if cur_lv > 0 else 0.0
        if p_up + p_down > 0.98:
            p_down = max(0.0, 0.98 - p_up)
        p_stay = max(0.0, 1.0 - p_up - p_down)

        outcomes: Dict[int, Tuple[float, float]] = {}

        def _add(ns: int, prob: float, gained: int) -> None:
            if prob <= 0.0:
                return
            r = -1.0 + 5.0 * gained - (2.0 * sens if mismatch else 0.0)
            if ns == self.terminal_state:
                r += 20.0
            if ns in outcomes:
                old_p, old_r = outcomes[ns]
                new_p = old_p + prob
                outcomes[ns] = (new_p, (old_p * old_r + prob * r) / new_p)
            else:
                outcomes[ns] = (prob, r)

        if p_up > 0.0:
            up_lv = list(levels)
            up_lv[topic] = min(2, cur_lv + 1)
            _add(encode_state(up_lv), p_up, 1)

        if p_down > 0.0:
            dn_lv = list(levels)
            dn_lv[topic] = max(0, cur_lv - 1)
            _add(encode_state(dn_lv), p_down, -1)

        _add(s, p_stay, 0)
        return [(ns, pr, rw) for ns, (pr, rw) in outcomes.items()]

    def step(self, action_id: int) -> Tuple[int, float, bool, Dict]:
        if self.state == self.terminal_state:
            return self.terminal_state, 0.0, True, {"terminated": True, "truncated": False}

        dist = self._transition_dist(self.state, int(action_id))
        probs = np.array([d[1] for d in dist], dtype=float)
        probs /= probs.sum()
        idx = int(self.rng.choice(len(dist), p=probs))
        next_state, _, reward = dist[idx]

        self.state = int(next_state)
        self.steps += 1
        terminated = self.state == self.terminal_state
        truncated = (not terminated) and (self.steps >= self.horizon)
        done = terminated or truncated
        return self.state, float(reward), done, {
            "terminated": terminated,
            "truncated": truncated,
            "levels": decode_state(self.state),
        }

    def get_model(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return exact P[s, a, s'] and R[s, a, s'] arrays built from _transition_dist."""
        P = np.zeros((self.n_states, self.n_actions, self.n_states), dtype=float)
        R = np.zeros((self.n_states, self.n_actions, self.n_states), dtype=float)
        for s in range(self.n_states):
            for a in range(self.n_actions):
                for ns, prob, rew in self._transition_dist(s, a):
                    P[s, a, ns] += prob
                    R[s, a, ns] = rew
        return P, R
