"""Member 1 — Environment and MDP architect.

Two environments, one package:

* ``MainLearningEnv``  20 topics x 4 activities, Gymnasium, BKT/IRT hybrid (Phase One).
                       Registered as ``AdaptiveLearningPath-v0``.
* ``StudentEnv``       5 topics, 243 states, 15 actions, exact P/R (Phase One toy).
"""
from .config import (MainEnvConfig, RewardWeights, TabularEnvConfig, TabularRewardConfig, load_population_params,
                     load_per_skill_params, student_seeds)
from .curriculum import MAIN_CURRICULUM, TABULAR_CURRICULUM, Curriculum, Topic, plot_prerequisite_graph
from .discrete_env import aggregate_outcomes
from .encoding import (ACTIVITIES, DIFFICULTIES, LEVEL_NAMES, decode_action, decode_state, decode_tabular_action,
                       encode_action, encode_state, encode_tabular_action)
from .gymnasium_env import MainLearningEnv
from .profiles import MAIN_PROFILE_SPECS, TABULAR_PROFILES, make_main_profile, resolve_tabular_profile
from .tabular_env import StudentEnv

import gymnasium as _gym

if "AdaptiveLearningPath-v0" not in _gym.registry:
    _gym.register(id="AdaptiveLearningPath-v0", entry_point=MainLearningEnv, max_episode_steps=None)

__all__ = [
    "MainLearningEnv", "StudentEnv", "aggregate_outcomes",
    "MainEnvConfig", "RewardWeights", "TabularEnvConfig", "TabularRewardConfig", "load_population_params",
    "load_per_skill_params",
    "student_seeds", "MAIN_CURRICULUM", "TABULAR_CURRICULUM", "Curriculum", "Topic",
    "plot_prerequisite_graph", "ACTIVITIES", "DIFFICULTIES", "LEVEL_NAMES", "encode_action", "decode_action",
    "encode_state", "decode_state", "encode_tabular_action", "decode_tabular_action", "MAIN_PROFILE_SPECS",
    "TABULAR_PROFILES", "make_main_profile", "resolve_tabular_profile",
]
