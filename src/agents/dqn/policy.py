"""Adapter so a trained DQN plugs into Member 2's evaluation code (policy.predict(obs, mask) -> int)."""
from __future__ import annotations


class DQNPolicy:
    def __init__(self, agent):
        self.agent = agent

    def reset(self) -> None:
        pass

    def predict(self, obs, mask) -> int:
        return self.agent.predict(obs, action_masks=mask)[0]
