"""Idea 19 (81-state, 12-action) Tabular RL, DP, Multi-Agent MC, and XAI package."""
from .dp import (
    FixedCurriculumPolicy,
    GreedyRulePolicy,
    RandomPolicy,
    evaluate_tabular_agent,
    policy_evaluation,
    policy_iteration,
    value_iteration,
)
from .env import (
    DIFFICULTIES,
    LEVELS,
    PROFILES,
    TOPICS,
    Idea19StudentEnv,
    action_label,
    decode_action,
    decode_state,
    encode_action,
    encode_state,
)
from .mc import OnPolicyMCAgent, mc_prediction
from .multiagent import TwoAgentMCTutor
from .offpolicy import OffPolicyMCAgent
from .xai import explain_tabular_decision, policy_heatmap_rows

__all__ = [
    "TOPICS",
    "LEVELS",
    "DIFFICULTIES",
    "PROFILES",
    "Idea19StudentEnv",
    "encode_state",
    "decode_state",
    "encode_action",
    "decode_action",
    "action_label",
    "policy_evaluation",
    "value_iteration",
    "policy_iteration",
    "RandomPolicy",
    "FixedCurriculumPolicy",
    "GreedyRulePolicy",
    "evaluate_tabular_agent",
    "mc_prediction",
    "OnPolicyMCAgent",
    "OffPolicyMCAgent",
    "TwoAgentMCTutor",
    "explain_tabular_decision",
    "policy_heatmap_rows",
]
