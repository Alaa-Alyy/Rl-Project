"""5-topic tabular StudentEnv (Phase One proposal sanity-check environment).

    from src.environment import StudentEnv
    env = StudentEnv(profile="average", horizon=40, seed=0)
    s = env.reset(seed=0)                       # int in 0..242
    s2, r, done, info = env.step(env.encode_action(topic=1, difficulty=0))
    P, R = env.get_model()                      # shapes (243, 15, 243)

States : 3**5 = 243, base-3 code of the five ASSISTments mathematics mastery levels
         Low=0, Medium=1, High=2; topic 0 is the least significant digit.
Actions: 5 topics x 3 difficulties (Easy, Medium, Hard) = 15.
Terminal: state 242 (all High), absorbing with zero reward.
Horizon: 30..50 (default 40); hitting it is a TRUNCATION (info["truncated"]).

This environment is the proposal's 5-topic tabular Q-learning sanity check and
also exports its exact model for DP and Monte Carlo agents.
"""
from __future__ import annotations

from typing import Mapping, Optional, Union

from .config import TabularEnvConfig
from .curriculum import TABULAR_CURRICULUM
from .discrete_env import DiscreteStudentEnv


class StudentEnv(DiscreteStudentEnv):
    """Proposal-aligned StudentEnv: 243 states, 15 actions, gamma 0.95."""

    def __init__(self, profile: Union[str, Mapping, None] = "average", config: Optional[TabularEnvConfig] = None,
                 seed: Optional[int] = None, **overrides):
        super().__init__(TABULAR_CURRICULUM, profile=profile, config=config, n_levels=3, n_difficulties=3,
                         seed=seed, horizon_range=(30, 50), **overrides)
