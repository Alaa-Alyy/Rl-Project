"""BKT / IRT hybrid student model for the 20-topic environment.

Three separate components with three separate information levels:

1. ``StudentSimulator``  (HIDDEN ground truth, never observed by the agent)
   * true mastery m_k in [0, 1] per topic,
   * IRT response model    P(correct) = G + (1 - S - G) * sigmoid(1.7 (theta + kappa (m_k - 0.5) - b))
     where theta is student ability and b the item difficulty
     (topic difficulty + activity offset). G and S act as the lower and
     upper asymptotes, exactly the BKT guess/slip roles.
   * BKT learning transition: a learning event happens with probability
     T_eff = T * activity_mult * prereq_factor * challenge_factor * frustration_factor;
     if it happens m_k <- m_k + rho_a (1 - m_k).
   * BKT forgetting with a time-dependent hazard
     P(forget) = F * (1 - exp(-dt / stability_k)); a forgetting event removes
     a fraction psi of the mastery above the student's prior knowledge.
   The answer (correct / wrong) is an EMISSION: it never changes m_k. Learning
   happens only through the transition. This is what prevents double
   counting: IRT decides how the student answers, BKT decides how the student
   learns. The only coupling is the "challenge factor" (zone of proximal
   development): a task whose success probability lies outside [0.4, 0.85]
   teaches less.

2. ``KnowledgeTracer``  (OBSERVABLE estimate, the "Assessment Agent" side)
   Bayesian Knowledge Tracing with the POPULATION parameters (the tutor does
   not know an individual student's T, S, G, F). It sees only the activity
   chosen, the answer and the step counter, so its estimate p_hat never
   contains hidden information.

3. ``HiddenAssessment``  (reward signal only)
   A mini-assessment of every topic administered by the simulator after each
   step. It uses its own random stream, so the practice answer stream cannot
   influence it, and it is never placed in the observation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Sequence

import numpy as np

from .encoding import EASY, HARD, LESSON, REVISION, N_ACTIVITIES

# ---------------------------------------------------------------------------
# Model constants (documented in docs/MDP_Specification.md)
# ---------------------------------------------------------------------------
IRT_SCALE = 1.7                 # logistic approximation of the normal ogive
KAPPA = 4.0                     # logits gained from 0 -> 1 mastery
ACTIVITY_DIFFICULTY_OFFSET = {EASY: -1.0, HARD: +1.0, REVISION: -0.5}
ACTIVITY_LEARN_MULT = np.array([1.0, 0.8, 1.2, 0.6])   # lesson, easy, hard, revision
ACTIVITY_GAIN = np.array([0.50, 0.40, 0.70, 0.30])     # rho_a, fraction of the remaining gap
REVISION_RESTORE = 0.6          # fraction of (peak - m) recovered by a successful revision
ACTIVITY_MINUTES = np.array([10.0, 4.0, 7.0, 5.0])     # base duration in minutes
TIME_NORMALISER = 10.0          # time_cost = minutes / 10
FORGET_FRACTION = 0.20          # psi
INITIAL_STABILITY = 8.0         # steps
STABILITY_GROWTH = np.array([1.10, 1.25, 1.35, 1.60])  # after a successful activity
MAX_STABILITY = 80.0
TRUE_PREREQ_READY = 0.6         # true prerequisite mastery at which learning is unimpeded
FRUSTRATION_STREAK = 3          # consecutive wrong answers that mark frustration
FRUSTRATION_LEARN_MULT = 0.7
MAX_LEARN_PROB = 0.95
ASSESS_GUESS, ASSESS_SLIP = 0.10, 0.05   # hidden assessment item parameters


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
@dataclass
class StudentParams:
    """Individual (hidden) parameters of one simulated student."""

    learn_rate: float
    forget_rate: float
    initial_mastery: float
    slip: float
    guess: float
    ability: float
    mismatch_sensitivity: float
    response_time: float
    profile_name: str = "custom"
    initial_mastery_per_topic: Optional[np.ndarray] = None

    def as_dict(self) -> Dict[str, object]:
        d = {k: getattr(self, k) for k in ("learn_rate", "forget_rate", "initial_mastery", "slip", "guess",
                                           "ability", "mismatch_sensitivity", "response_time", "profile_name")}
        return d


def sample_student(profile: Mapping, n_topics: int, rng: np.random.Generator,
                   randomize: bool = True) -> StudentParams:
    """Draw one student from a profile, optionally jittering the parameters.

    Jitter (randomised profiles, Phase One): log-normal multiplicative noise
    (sd 0.2) on rates, normal noise (sd 0.3) on ability; initial mastery per
    topic varies uniformly between 0.5x and 1.5x the profile mean.
    """
    p = dict(profile)
    if randomize:
        def lognorm(x, sd=0.2):
            return float(x) * float(np.exp(rng.normal(0.0, sd)))
        p["learn_rate"] = min(MAX_LEARN_PROB, lognorm(p["learn_rate"]))
        p["forget_rate"] = min(0.95, lognorm(p["forget_rate"]))
        p["slip"] = float(np.clip(lognorm(p["slip"], 0.15), 0.01, 0.45))
        p["guess"] = float(np.clip(lognorm(p["guess"], 0.15), 0.01, 0.45))
        p["ability"] = float(p["ability"] + rng.normal(0.0, 0.3))
        p["response_time"] = lognorm(p["response_time"], 0.1)
    if p["slip"] + p["guess"] >= 0.95:
        p["guess"] = 0.95 - p["slip"]
    scale = rng.uniform(0.5, 1.5, size=n_topics) if randomize else np.ones(n_topics)
    m0 = np.clip(float(p["initial_mastery"]) * scale, 0.0, 0.6)
    return StudentParams(
        learn_rate=float(p["learn_rate"]), forget_rate=float(p["forget_rate"]),
        initial_mastery=float(p["initial_mastery"]), slip=float(p["slip"]), guess=float(p["guess"]),
        ability=float(p["ability"]), mismatch_sensitivity=float(p["mismatch_sensitivity"]),
        response_time=float(p["response_time"]), profile_name=str(p.get("name", "custom")),
        initial_mastery_per_topic=m0,
    )


# ---------------------------------------------------------------------------
# Hidden simulator
# ---------------------------------------------------------------------------
@dataclass
class StepOutcome:
    """Everything the simulator produced in one step (hidden + observable parts)."""

    topic: int
    activity: int
    correct: Optional[bool]          # None for a lesson (no graded item)
    p_success: Optional[float]       # true success probability of the served item
    learned: bool                    # did a learning event happen?
    mastery_before: float
    mastery_after: float
    forgotten_topics: list
    minutes: float
    time_cost: float
    learn_prob: float
    challenge_factor: float
    prereq_factor: float
    frustrated: bool


class StudentSimulator:
    """Hidden ground-truth learner (BKT transitions + IRT responses)."""

    def __init__(self, params: StudentParams, difficulties: Sequence[float],
                 prerequisites: Sequence[Sequence[int]], difficulty_scale: float = 1.0,
                 success_band=(0.4, 0.85), forgetting: bool = True):
        self.params = params
        self.n = len(difficulties)
        self.b = np.asarray(difficulties, dtype=float) * difficulty_scale
        self.prereqs = [tuple(p) for p in prerequisites]
        self.band = success_band
        self.forgetting = forgetting
        m0 = params.initial_mastery_per_topic
        self.m0 = np.full(self.n, params.initial_mastery) if m0 is None else np.asarray(m0, dtype=float).copy()
        self.mastery = self.m0.copy()
        self.peak = self.mastery.copy()
        self.stability = np.full(self.n, INITIAL_STABILITY)
        self.last_practice = np.full(self.n, -1, dtype=int)   # -1 = never practised
        self.consecutive_failures = 0
        self.t = 0

    # ---------------------------------------------------------------- queries
    def item_difficulty(self, topic: int, activity: int) -> Optional[float]:
        if activity == LESSON:
            return None
        return float(self.b[topic] + ACTIVITY_DIFFICULTY_OFFSET[activity])

    def p_correct(self, topic: int, activity: int, mastery: Optional[float] = None) -> Optional[float]:
        """IRT success probability with BKT guess/slip asymptotes (None for lessons)."""
        b = self.item_difficulty(topic, activity)
        if b is None:
            return None
        m = self.mastery[topic] if mastery is None else mastery
        p = self.params
        z = IRT_SCALE * (p.ability + KAPPA * (m - 0.5) - b)
        return float(p.guess + (1.0 - p.slip - p.guess) * sigmoid(z))

    def prereq_factor(self, topic: int) -> float:
        pre = self.prereqs[topic]
        if not pre:
            return 1.0
        ready = min(min(1.0, self.mastery[j] / TRUE_PREREQ_READY) for j in pre)
        return float(max(0.05, ready ** 2))

    def challenge_factor(self, topic: int, activity: int, p_success: Optional[float]) -> float:
        mu = self.params.mismatch_sensitivity
        lo, hi = self.band
        if activity == LESSON:
            excess = max(0.0, self.mastery[topic] - 0.5) / 0.5      # lessons on known material are boring
            return float(max(0.05, 1.0 - 0.8 * mu * excess))
        if p_success > hi:
            dist = (p_success - hi) / (1.0 - hi)
        elif p_success < lo:
            dist = (lo - p_success) / lo
        else:
            dist = 0.0
        return float(max(0.05, 1.0 - mu * dist))

    # ------------------------------------------------------------------- step
    def step(self, topic: int, activity: int, rng: np.random.Generator) -> StepOutcome:
        """Apply one activity. Order: answer (emission) -> learning -> forgetting -> clock."""
        p = self.params
        m_before = float(self.mastery[topic])
        p_succ = self.p_correct(topic, activity)

        # 1. emission: the answer (does NOT change mastery)
        correct: Optional[bool] = None
        if p_succ is not None:
            correct = bool(rng.random() < p_succ)
            self.consecutive_failures = 0 if correct else self.consecutive_failures + 1
        frustrated = (p_succ is not None and p_succ < self.band[0]) or \
            self.consecutive_failures >= FRUSTRATION_STREAK

        # 2. BKT learning transition
        pre_f = self.prereq_factor(topic)
        ch_f = self.challenge_factor(topic, activity, p_succ)
        fr_f = FRUSTRATION_LEARN_MULT if self.consecutive_failures >= FRUSTRATION_STREAK else 1.0
        learn_prob = float(min(MAX_LEARN_PROB, p.learn_rate * ACTIVITY_LEARN_MULT[activity] * pre_f * ch_f * fr_f))
        learned = bool(rng.random() < learn_prob)
        if learned:
            m = self.mastery[topic]
            if activity == REVISION:
                m = m + REVISION_RESTORE * max(0.0, self.peak[topic] - m)
            m = m + ACTIVITY_GAIN[activity] * (1.0 - m)
            self.mastery[topic] = min(1.0, m)
        self.peak[topic] = max(self.peak[topic], self.mastery[topic])
        if correct or (activity == LESSON and learned) or (activity == REVISION and learned):
            self.stability[topic] = min(MAX_STABILITY, self.stability[topic] * STABILITY_GROWTH[activity])
        self.last_practice[topic] = self.t

        # 3. time-dependent forgetting on the other practised topics
        forgotten = []
        if self.forgetting:
            for k in range(self.n):
                if k == topic or self.last_practice[k] < 0:
                    continue
                dt = self.t - self.last_practice[k]
                hazard = p.forget_rate * (1.0 - np.exp(-dt / self.stability[k]))
                if rng.random() < hazard:
                    self.mastery[k] = self.m0[k] + (self.mastery[k] - self.m0[k]) * (1.0 - FORGET_FRACTION)
                    forgotten.append(k)

        # 4. time spent (log-normal noise, struggling takes longer)
        minutes = ACTIVITY_MINUTES[activity] * p.response_time * float(np.exp(rng.normal(0.0, 0.25)))
        if correct is False:
            minutes *= 1.3
        self.t += 1
        return StepOutcome(topic, activity, correct, p_succ, learned, m_before, float(self.mastery[topic]),
                           forgotten, float(minutes), float(minutes / TIME_NORMALISER), learn_prob, ch_f,
                           pre_f, bool(frustrated))

    def all_mastered(self, threshold: float) -> bool:
        return bool(np.all(self.mastery >= threshold))


# ---------------------------------------------------------------------------
# Observable knowledge tracing (Bayesian, population parameters)
# ---------------------------------------------------------------------------
class KnowledgeTracer:
    """Bayesian knowledge tracer with POPULATION parameters (observable side).

    It is the BKT idea (hidden knowledge, learn/forget transitions, slip/guess
    emissions, Bayes update after every answer) applied to the simulator's
    continuous mastery, solved exactly on a grid:

    * belief over each topic's mastery m_k on a 21-point grid in [0, 1]
      (initial continuous-mastery prior calibrated separately on validation data);
    * belief over the student's ability theta on a 13-point grid
      (prior: N(0, ability_sd)), shared by all topics;
    * after an answer the joint likelihood
      P(correct | theta, m) = G + (1-S-G) sigmoid(1.7 (theta + kappa (m-0.5) - b))
      is used for a Bayes update and the joint belief is projected back onto
      the product of its two marginals (assumed-density filtering);
    * after every step the BKT learning transition (topic-specific calibrated T_k,
      activity multiplier, prerequisite and challenge factors evaluated on the
      ESTIMATES) and the time-dependent forgetting transition are applied to
      the grid belief.

    Only observable events are used: activity, graded answer, step counter and
    the item difficulties (content properties known to the tutor). The
    individual student's T, S, G, F and ability are never read. Estimating
    ability jointly is what stops a high-ability student's easy correct
    answers from being mistaken for mastery.
    """

    GRID = np.linspace(0.0, 1.0, 21)
    THETA = np.linspace(-3.0, 3.0, 13)

    def __init__(self, n_topics: int, population: Mapping, difficulties: Optional[Sequence[float]] = None,
                 prerequisites: Optional[Sequence[Sequence[int]]] = None, difficulty_scale: float = 1.0,
                 success_band=(0.4, 0.85), topic_names: Optional[Sequence[str]] = None,
                 per_topic_params: Optional[Mapping] = None, initial_mastery_prior: float = 0.55):
        self.n = n_topics
        if not 0.0 <= float(initial_mastery_prior) <= 1.0:
            raise ValueError("initial_mastery_prior must be in [0, 1]")
        self.initial_mastery_prior = float(initial_mastery_prior)
        # Build per-topic BKT param arrays; fall back to population for any missing skill.
        def _arr(key: str) -> np.ndarray:
            pop_val = float(population[key])
            arr = np.full(n_topics, pop_val)
            if per_topic_params and topic_names:
                for k, name in enumerate(topic_names):
                    if name in per_topic_params and key in per_topic_params[name]:
                        arr[k] = float(per_topic_params[name][key])
            return arr
        self.prior_k  = _arr("prior")
        self.learn_k  = _arr("learn")
        self.slip_k   = _arr("slip")
        self.guess_k  = _arr("guess")
        self.forget_k = _arr("forget")
        # Scalar aliases kept for backward compat and fallback paths.
        self.prior  = float(population["prior"])
        self.learn  = float(population["learn"])
        self.slip   = float(population["slip"])
        self.guess  = float(population["guess"])
        self.forget = float(population["forget"])
        sd = float(population.get("ability_sd", 1.0))
        self.b = np.zeros(n_topics) if difficulties is None else np.asarray(difficulties, float) * difficulty_scale
        self.prereqs = [()] * n_topics if prerequisites is None else [tuple(p) for p in prerequisites]
        self.band = success_band
        self.belief = np.tile(self._point_mass(self.initial_mastery_prior), (n_topics, 1))
        theta_prior = np.exp(-0.5 * (self.THETA / sd) ** 2)
        self.theta_belief = theta_prior / theta_prior.sum()
        self.stability = np.full(n_topics, INITIAL_STABILITY)
        self.last_practice = np.full(n_topics, -1, dtype=int)
        self.t = 0
        self._refresh()

    # ------------------------------------------------------------ helpers
    def _point_mass(self, value: float) -> np.ndarray:
        """Distribute a point mass at ``value`` over the two neighbouring grid points."""
        g = self.GRID
        x = float(np.clip(value, 0.0, 1.0)) * (len(g) - 1)
        lo = int(np.floor(x))
        hi = min(lo + 1, len(g) - 1)
        w = np.zeros(len(g))
        w[lo] += 1.0 - (x - lo)
        w[hi] += x - lo
        return w

    def _push(self, belief: np.ndarray, mapped: np.ndarray, prob: float) -> np.ndarray:
        """Mixture: with probability ``prob`` each grid point m moves to mapped[m]."""
        g = self.GRID
        x = np.clip(mapped, 0.0, 1.0) * (len(g) - 1)
        lo = np.floor(x).astype(int)
        hi = np.minimum(lo + 1, len(g) - 1)
        frac = x - lo
        moved = np.zeros_like(belief)
        np.add.at(moved, lo, belief * (1 - frac))
        np.add.at(moved, hi, belief * frac)
        return (1 - prob) * belief + prob * moved

    def _refresh(self) -> None:
        self.p = self.belief @ self.GRID

    def likelihood(self, topic: int, activity: int) -> np.ndarray:
        """P(correct | theta_i, m_j) for the served item, shape (13, 21)."""
        b = self.b[topic] + ACTIVITY_DIFFICULTY_OFFSET[activity]
        z = IRT_SCALE * (self.THETA[:, None] + KAPPA * (self.GRID[None, :] - 0.5) - b)
        g_k, s_k = self.guess_k[topic], self.slip_k[topic]
        return g_k + (1 - s_k - g_k) * sigmoid(z)

    @property
    def ability_estimate(self) -> float:
        return float(self.theta_belief @ self.THETA)

    # ------------------------------------------------------------- update
    def update(self, topic: int, activity: int, correct: Optional[bool]) -> None:
        if correct is not None:                                    # Bayes step (ADF projection)
            like = self.likelihood(topic, activity)
            if not correct:
                like = 1.0 - like
            joint = self.theta_belief[:, None] * self.belief[topic][None, :] * like
            joint /= joint.sum()
            self.belief[topic] = joint.sum(axis=0)
            self.theta_belief = joint.sum(axis=1)
            self._refresh()
        # BKT learning transition with per-topic calibrated T_k and estimate factors
        pre = self.prereqs[topic]
        pre_f = 1.0 if not pre else max(0.05, min(min(1.0, self.p[j] / TRUE_PREREQ_READY) for j in pre) ** 2)
        pred = self.predicted_p_success(topic, activity)
        lo, hi = self.band
        if pred is None:
            ch_f = max(0.05, 1.0 - 0.8 * max(0.0, self.p[topic] - 0.5) / 0.5)
        else:
            dist = (pred - hi) / (1 - hi) if pred > hi else ((lo - pred) / lo if pred < lo else 0.0)
            ch_f = max(0.05, 1.0 - dist)
        t_eff = min(MAX_LEARN_PROB, self.learn_k[topic] * ACTIVITY_LEARN_MULT[activity] * pre_f * ch_f)
        g = self.GRID
        self.belief[topic] = self._push(self.belief[topic], g + ACTIVITY_GAIN[activity] * (1 - g), t_eff)
        if correct or activity == LESSON:
            self.stability[topic] = min(MAX_STABILITY, self.stability[topic] * STABILITY_GROWTH[activity])
        self.last_practice[topic] = self.t
        # time-dependent forgetting transition on every other practised topic
        for k in range(self.n):
            if k == topic or self.last_practice[k] < 0:
                continue
            dt = self.t - self.last_practice[k]
            # Apply the per-skill calibrated forgetting rate and baseline prior.
            # The scalar aliases are retained for compatibility, but they are
            # not the right parameters for a topic-specific transition.
            prior_k = self.prior_k[k]
            hazard = self.forget_k[k] * (1 - np.exp(-dt / self.stability[k]))
            mapped = np.where(g > prior_k, prior_k + (g - prior_k) * (1 - FORGET_FRACTION), g)
            self.belief[k] = self._push(self.belief[k], mapped, hazard)
        self.t += 1
        self._refresh()

    def retention(self) -> np.ndarray:
        """Estimated retention exp(-dt/stability) in [0, 1]; 0 for never-practised topics."""
        dt = np.where(self.last_practice >= 0, self.t - self.last_practice, 0)
        r = np.exp(-dt / self.stability)
        return np.where(self.last_practice >= 0, r, 0.0)

    def predicted_p_success(self, topic: int, activity: int) -> Optional[float]:
        """Posterior predictive probability of a correct answer (observable)."""
        if activity == LESSON:
            return None
        like = self.likelihood(topic, activity)
        return float(self.theta_belief @ like @ self.belief[topic])


# ---------------------------------------------------------------------------
# Hidden mini-assessment
# ---------------------------------------------------------------------------
class HiddenAssessment:
    """Hidden mini-assessment used ONLY for the reward.

    Items follow a linear BKT emission q(m) = G_a + (1 - S_a - G_a) m, so the
    unbounded inverse score is unbiased. In sampled mode it is clipped to
    [0, 1], which can bias the result near the endpoints. Expected mode returns
    mastery directly and sampled mode uses a dedicated random stream.
    """

    def __init__(self, mode: str = "expected", n_items: int = 10, rng: Optional[np.random.Generator] = None):
        if mode not in ("expected", "sampled"):
            raise ValueError("assessment mode must be 'expected' or 'sampled'")
        self.mode = mode
        self.n_items = int(n_items)
        if mode == "sampled" and self.n_items < 1:
            raise ValueError("sampled assessment requires at least one item")
        self.rng = rng if rng is not None else np.random.default_rng()

    def assess(self, true_mastery: np.ndarray) -> np.ndarray:
        m = np.asarray(true_mastery, dtype=float)
        if self.mode == "expected":
            return m.copy()
        q = ASSESS_GUESS + (1 - ASSESS_SLIP - ASSESS_GUESS) * m
        score = self.rng.binomial(self.n_items, q) / self.n_items
        return np.clip((score - ASSESS_GUESS) / (1 - ASSESS_SLIP - ASSESS_GUESS), 0.0, 1.0)

