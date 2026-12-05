"""Typed contracts shared with the rest of the team.

Nothing here implements another member's agent. It only fixes the shapes of
what the environment produces and what agents are expected to expose, so that
everyone can code against the same contract from day one.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

import numpy as np

# An episode, as stored by the Monte Carlo members: [(s_0, a_0, r_1), (s_1, a_1, r_2), ...]
Episode = List[Tuple[int, int, float]]


@runtime_checkable
class TabularEnvProtocol(Protocol):
    """Task Distribution environment API (implemented by StudentEnv)."""

    n_states: int
    n_actions: int

    def reset(self, seed: Optional[int] = None) -> int: ...
    def step(self, action_id: int) -> Tuple[int, float, bool, dict]: ...
    def get_model(self) -> Tuple[np.ndarray, np.ndarray]: ...


@runtime_checkable
class AgentProtocol(Protocol):
    """Common agent interface (implemented by Members 3, 4, 5; documented here only).

    Tabular agents keep ``Q`` with shape (n_states, n_actions) and a visit
    counter ``N`` with the same shape (int64).
    """

    def select_action(self, s: int, greedy: bool = False) -> int: ...
    def train(self, env: TabularEnvProtocol, n_episodes: int) -> list: ...
    def save(self, path: str) -> None: ...
    def load(self, path: str) -> None: ...


# ---------------------------------------------------------------------------
# Shared blackboard (Phase One multi-agent architecture)
# ---------------------------------------------------------------------------
@dataclass
class StudentEnvMessage:          # Student Environment -> blackboard
    topic: int
    activity: int
    correct: Optional[bool]
    time_spent_minutes: float


@dataclass
class AssessmentMessage:          # environment-side knowledge tracing for the Assessment Agent
    estimated_mastery: List[float]
    recent_accuracy: List[float]
    attempts: List[int]
    knowledge_gaps: List[int]     # topics with estimate < prerequisite threshold that unlock others


@dataclass
class CurriculumMessage:          # prerequisite information for the Curriculum Agent
    action_mask: List[bool]
    candidate_topics: List[int]   # topics with at least one valid action
    locked_topics: Dict[int, List[int]]   # topic -> unmet prerequisite ids
    prereq_threshold: float


@dataclass
class RecommendationMessage:      # what was executed (the RL agent fills Q-values itself)
    action_id: int
    description: str
    was_valid: bool


@dataclass
class ProgressMessage:            # reward decomposition + alerts for the Progress Monitor
    reward: float
    reward_components: Dict[str, float]
    weighted_components: Dict[str, float]
    alerts: List[str]


@dataclass
class ExplanationContext:         # raw material for the Explanation Agent
    topic_name: str
    activity_name: str
    topic_estimate: float
    prerequisite_names: List[str]
    prerequisite_estimates: List[float]
    unlocks: List[str]
    predicted_p_success: Optional[float]


@dataclass
class BlackboardSnapshot:
    step: int
    student: StudentEnvMessage
    assessment: AssessmentMessage
    curriculum: CurriculumMessage
    recommendation: RecommendationMessage
    progress: ProgressMessage
    explanation: ExplanationContext

    def as_dict(self) -> dict:
        return asdict(self)
