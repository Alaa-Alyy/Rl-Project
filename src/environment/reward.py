"""Phase One reward with full decomposition.

    r_t = alpha * dmastery
        + beta  * mastery_bonus
        - lam   * time_cost
        - delta * 1[P(success) outside [0.40, 0.85]]
        - eta   * prereq_violation

Definitions used by MainLearningEnv:
    dmastery        sum over ALL topics of the change of the hidden-assessment
                    score between consecutive steps. Summing over all topics
                    makes forgetting visible (negative) and makes the term a
                    telescoping sum: sum_t dmastery_t = A_T - A_0, so cycles of
                    forgetting and relearning earn exactly nothing.
    mastery_bonus   ANTI-FARMING MODIFICATION (documented): 1 only the first
                    time in the episode a topic's expected hidden assessment reaches the
                    threshold. The literal "1[topic mastered]" would pay the
                    bonus every time an already-mastered topic is practised.
                    The literal version can still be selected with
                    ``bonus_once_per_topic=False`` for ablations.
    time_cost       minutes spent / 10 (stochastic).
    challenge       1 if the TRUE success probability of the served item is
                    outside the band. Lessons have no graded item -> 0.
    prereq_violation 1 if the chosen topic has a prerequisite whose ESTIMATED
                    mastery is below the prerequisite threshold (the same rule
                    as the action mask, so a masked agent never pays it).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Optional

from .config import RewardWeights


@dataclass
class RewardComponents:
    """Raw (unweighted) reward terms of one step."""

    delta_mastery: float = 0.0
    mastery_bonus: float = 0.0
    time_cost: float = 0.0
    challenge_violation: float = 0.0
    prereq_violation: float = 0.0

    def as_dict(self) -> Dict[str, float]:
        return asdict(self)


def weighted_components(c: RewardComponents, w: RewardWeights) -> Dict[str, float]:
    """Signed contribution of each term to the reward (they sum to the total)."""
    return {
        "mastery_gain": w.alpha * c.delta_mastery,
        "mastery_bonus": w.beta * c.mastery_bonus,
        "time_cost": -w.lam * c.time_cost,
        "challenge_penalty": -w.delta * c.challenge_violation,
        "prereq_penalty": -w.eta * c.prereq_violation,
    }


def total_reward(c: RewardComponents, w: RewardWeights) -> float:
    return float(sum(weighted_components(c, w).values()))


def challenge_violation(p_success: Optional[float], band=(0.4, 0.85)) -> float:
    if p_success is None:
        return 0.0
    return float(p_success < band[0] or p_success > band[1])
