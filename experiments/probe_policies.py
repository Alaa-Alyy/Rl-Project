"""Probe policies used ONLY to validate the environment and tune the reward.

They are hand-written heuristics, not learning agents and not Member 2's
official baselines. They exist to answer environment questions such as "does
an easy-question farmer earn less reward than a sensible tutor?".

Every policy has the signature ``policy(env, info, rng) -> action_id`` and only
reads OBSERVABLE quantities (estimated mastery, mask, retention, predicted
success). None of them looks at ``info['hidden']``.
"""
from __future__ import annotations

from typing import Callable, Dict, List

import numpy as np

from src.environment.encoding import EASY, HARD, LESSON, REVISION, N_ACTIVITIES

Policy = Callable[[object, dict, np.random.Generator], int]


def _unlocked_topics(env, info) -> List[int]:
    mask = info["action_mask"]
    return [k for k in range(env.n_topics) if mask[k * N_ACTIVITIES]]


def _activity_for(env, topic: int) -> int:
    """Lesson for new material, otherwise the hardest practice inside the challenge band."""
    p = env.tracer.p[topic]
    if p < 0.3:
        return LESSON
    lo, hi = env.cfg.success_band
    for act in (HARD, EASY):
        pred = env.tracer.predicted_p_success(topic, act)
        if lo <= pred <= hi:
            return act
    return LESSON if env.tracer.predicted_p_success(topic, EASY) < lo else HARD


def zpd_tutor(env, info, rng) -> int:
    """Sensible tutor: revise fading mastered topics, else work on the earliest unfinished unlocked topic."""
    ret = env.tracer.retention()
    est = env.tracer.p
    fading = [k for k in _unlocked_topics(env, info) if est[k] >= 0.7 and 0 < ret[k] < 0.35]
    if fading:
        return int(fading[0] * N_ACTIVITIES + REVISION)
    depth = env.curriculum.depth()
    todo = [k for k in _unlocked_topics(env, info) if est[k] < env.cfg.mastery_threshold]
    if not todo:
        todo = _unlocked_topics(env, info)
    topic = min(todo, key=lambda k: (depth[k], k))
    return int(topic * N_ACTIVITIES + _activity_for(env, topic))


def fixed_path(env, info, rng) -> int:
    """Course order; move on once the estimate reaches 0.8."""
    for k in env.curriculum.topological_order():
        if env.tracer.p[k] < 0.8 and info["action_mask"][k * N_ACTIVITIES]:
            act = LESSON if env.tracer.p[k] < 0.3 else (EASY if env.tracer.p[k] < 0.6 else HARD)
            return int(k * N_ACTIVITIES + act)
    return int(np.flatnonzero(info["action_mask"])[0])


def random_valid(env, info, rng) -> int:
    return int(rng.choice(np.flatnonzero(info["action_mask"])))


def random_unmasked(env, info, rng) -> int:
    """Ignores the mask (ablation 'without action mask')."""
    return int(rng.integers(env.n_actions))


def easy_farmer(env, info, rng) -> int:
    """Reward-hacking probe: easy questions on the best-known topic (high practice accuracy)."""
    topic = int(np.argmax(np.where(info["action_mask"][::N_ACTIVITIES], env.tracer.p, -1)))
    return int(topic * N_ACTIVITIES + EASY)


def bonus_farmer(env, info, rng) -> int:
    """Reward-hacking probe: keep practising one topic after it is mastered (bonus farming)."""
    topic = int(np.argmax(np.where(info["action_mask"][::N_ACTIVITIES], env.tracer.p, -1)))
    return int(topic * N_ACTIVITIES + (HARD if env.tracer.p[topic] > 0.5 else LESSON))


def lesson_loop(env, info, rng) -> int:
    """Unnecessary-loop probe: the same lesson forever."""
    return int(0 * N_ACTIVITIES + LESSON)


def hard_rusher(env, info, rng) -> int:
    """Too-hard probe: hard practice on the most advanced unlocked topic."""
    depth = env.curriculum.depth()
    topic = max(_unlocked_topics(env, info), key=lambda k: (depth[k], k))
    return int(topic * N_ACTIVITIES + HARD)


def prereq_skipper(env, info, rng) -> int:
    """Curriculum-violation probe: lessons on the first LOCKED topic (ignores the mask)."""
    locked = [k for k in env.curriculum.topological_order() if not info["action_mask"][k * N_ACTIVITIES]]
    topic = locked[0] if locked else 0
    return int(topic * N_ACTIVITIES + LESSON)


POLICIES: Dict[str, Policy] = {
    "zpd_tutor": zpd_tutor,
    "fixed_path": fixed_path,
    "random_valid": random_valid,
    "random_unmasked": random_unmasked,
    "easy_farmer": easy_farmer,
    "bonus_farmer": bonus_farmer,
    "lesson_loop": lesson_loop,
    "hard_rusher": hard_rusher,
    "prereq_skipper": prereq_skipper,
}
HACKING_PROBES = ("easy_farmer", "bonus_farmer", "lesson_loop", "hard_rusher", "prereq_skipper")


def run_episode(env, policy: Policy, seed: int, profile=None, record: bool = False) -> dict:
    """Run one episode; returns totals (and the per-step trace if ``record``)."""
    rng = np.random.default_rng(seed + 7_777_777)
    options = {"profile": profile} if profile is not None else None
    obs, info = env.reset(seed=seed, options=options)
    m_start = env.student.mastery.copy()
    total = disc = 0.0
    comps = {k: 0.0 for k in ("mastery_gain", "mastery_bonus", "time_cost", "challenge_penalty", "prereq_penalty")}
    n_correct = n_graded = violations = frustrated = 0
    trace = []
    raw = {}
    step_to_80 = None
    for t in range(env.horizon):
        a = policy(env, info, rng)
        obs, r, term, trunc, info = env.step(a)
        total += r
        disc += (env.gamma ** t) * r
        for k, v in info["weighted_components"].items():
            comps[k] += v
        for k, v in info["reward_components"].items():
            raw[f"raw_{k}"] = raw.get(f"raw_{k}", 0.0) + v
            raw[f"draw_{k}"] = raw.get(f"draw_{k}", 0.0) + (env.gamma ** t) * v
        if info["correct"] is not None:
            n_graded += 1
            n_correct += int(info["correct"])
        violations += int(info["prereq_violation"])
        frustrated += int(info["frustrated"])
        if step_to_80 is None and float(np.mean(info["hidden"]["true_mastery"])) >= 0.8:
            step_to_80 = t + 1
        if record:
            trace.append({"t": t + 1, "action": a, "reward": r, "correct": info["correct"],
                          "true_mean": float(info["hidden"]["true_mastery"].mean()),
                          "est_mean": float(info["estimated_mastery"].mean()),
                          "valid_actions": info["valid_action_count"], **info["reward_components"]})
        if term or trunc:
            break
    m_end = env.student.mastery
    gain = float(np.sum(m_end - m_start))
    nlg = float(np.mean((m_end - m_start) / np.maximum(1e-9, 1 - m_start)))   # normalised learning gain
    out = {
        "return": total, "discounted_return": disc, "true_gain": gain, "normalized_gain": nlg,
        "final_true_mean": float(m_end.mean()), "topics_mastered": int(np.sum(m_end >= env.cfg.mastery_threshold)),
        "practice_accuracy": n_correct / n_graded if n_graded else np.nan,
        "violation_rate": violations / (t + 1), "frustration_rate": frustrated / (t + 1),
        "steps": t + 1, "steps_to_80": step_to_80 if step_to_80 is not None else np.nan,
        "profile": env.student.params.profile_name, **{f"sum_{k}": v for k, v in comps.items()}, **raw,
    }
    if record:
        out["trace"] = trace
    return out


def mean_ci(x, z: float = 1.96):
    """Mean and half-width of a normal-approximation 95% confidence interval."""
    x = np.asarray([v for v in x if not np.isnan(v)], dtype=float)
    if len(x) == 0:
        return np.nan, np.nan
    if len(x) == 1:
        return float(x[0]), 0.0
    return float(x.mean()), float(z * x.std(ddof=1) / np.sqrt(len(x)))
