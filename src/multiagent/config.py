"""Thresholds shared by the Member 5 multi-agent components."""
from dataclasses import dataclass


@dataclass(frozen=True)
class MultiAgentConfig:
    """Settings for progress alerts and forced revision decisions."""

    stagnation_gain_threshold: float = 0.01
    stagnation_steps: int = 10
    forgetting_threshold: float = 0.15
    revision_cooldown_steps: int = 10


DEFAULT_MULTIAGENT_CONFIG = MultiAgentConfig()
