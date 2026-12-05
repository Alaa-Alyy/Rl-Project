"""State and action encoders shared by all environments.

Main environment (Phase One)
    action_id = topic * 4 + activity          (0..79)
    activity  : 0 Lesson, 1 Easy practice, 2 Hard practice, 3 Revision

StudentEnv tabular toy MDP (five-topic proposal environment)
    state_id  = sum_k level_k * L**k          (base-L, topic 0 is the least
                                               significant digit; 3**5 = 243)
    action_id = topic * D + difficulty        (5 * 3 = 15)
    difficulty: 0 Easy, 1 Medium, 2 Hard
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

ACTIVITIES: Tuple[str, ...] = ("Lesson", "Easy practice", "Hard practice", "Revision")
N_ACTIVITIES = len(ACTIVITIES)
LESSON, EASY, HARD, REVISION = range(4)

DIFFICULTIES: Tuple[str, ...] = ("Easy", "Medium", "Hard")
LEVEL_NAMES: Tuple[str, ...] = ("Low", "Medium", "High")


# --------------------------------------------------------------------------
# Main environment: (topic, activity) <-> action id
# --------------------------------------------------------------------------
def encode_action(topic: int, activity: int, n_topics: int = 20) -> int:
    topic = validate_action_id(topic, n_topics)
    activity = validate_action_id(activity, N_ACTIVITIES)
    return topic * N_ACTIVITIES + activity


def decode_action(action_id: int, n_topics: int = 20) -> Tuple[int, int]:
    a = validate_action_id(action_id, n_topics * N_ACTIVITIES)
    return divmod(a, N_ACTIVITIES)


def validate_action_id(action_id, n_actions: int) -> int:
    """Return the action as int or raise ValueError (wrong type or out of range)."""
    if isinstance(action_id, np.ndarray):
        if action_id.size != 1:
            raise ValueError(f"action must be a scalar, got shape {action_id.shape}")
        action_id = action_id.item()
    if isinstance(action_id, (bool, np.bool_)):
        raise ValueError("action id must be an integer, not bool")
    if isinstance(action_id, (float, np.floating)) and not float(action_id).is_integer():
        raise ValueError(f"action id {action_id} is not an integer")
    try:
        a = int(action_id)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"action id {action_id!r} is not an integer") from exc
    if not 0 <= a < n_actions:
        raise ValueError(f"action id {a} outside valid range 0..{n_actions - 1}")
    return a


def describe_action(action_id: int, topic_names: Sequence[str]) -> str:
    topic, activity = decode_action(action_id, len(topic_names))
    return f"{ACTIVITIES[activity]} on '{topic_names[topic]}'"


# --------------------------------------------------------------------------
# Tabular environments: mastery vector <-> state id (base-L)
# --------------------------------------------------------------------------
def encode_state(levels: Sequence[int], n_levels: int = 3) -> int:
    s = 0
    for k, lvl in enumerate(levels):
        lvl = validate_action_id(lvl, n_levels)
        s += lvl * n_levels ** k
    return int(s)


def decode_state(state_id: int, n_topics: int = 5, n_levels: int = 3) -> List[int]:
    n_states = n_levels ** n_topics
    s = validate_action_id(state_id, n_states)  # same integer/range checks
    levels = []
    for _ in range(n_topics):
        levels.append(s % n_levels)
        s //= n_levels
    return levels


def encode_tabular_action(topic: int, difficulty: int, n_difficulties: int = 3, n_topics: int = 5) -> int:
    topic = validate_action_id(topic, n_topics)
    difficulty = validate_action_id(difficulty, n_difficulties)
    return topic * n_difficulties + difficulty


def decode_tabular_action(action_id: int, n_difficulties: int = 3, n_topics: int = 5) -> Tuple[int, int]:
    a = validate_action_id(action_id, n_topics * n_difficulties)
    return a // n_difficulties, a % n_difficulties
