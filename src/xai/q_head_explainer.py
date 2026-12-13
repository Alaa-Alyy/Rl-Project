"""Explain a DQN action by decomposing its total Q-value into reward heads."""

from __future__ import annotations

import numpy as np

from src.agents.dqn import HEAD_NAMES


class QHeadExplainer:
    """Explain the contribution of each reward head to one action's Q-value."""

    def __init__(self, agent):
        if not hasattr(agent, "q_head_values") or not hasattr(agent, "q_values"):
            raise TypeError("agent must expose q_head_values and q_values")

        self.agent = agent
        self.head_names = tuple(HEAD_NAMES)

        self.reward_scale = float(
            getattr(agent, "cfg", {}).get("reward_scale", 1.0)
        )
        if not np.isfinite(self.reward_scale) or self.reward_scale <= 0:
            raise ValueError("agent reward_scale must be a positive finite number")

    def explain(self, observation: np.ndarray, action_id: int) -> dict:
        """Return per-head contributions for the selected action."""

        obs = np.asarray(observation, dtype=np.float32)

        if obs.ndim != 1:
            raise ValueError("observation must be a one-dimensional vector")
        if not np.isfinite(obs).all():
            raise ValueError("observation contains non-finite values")

        action_id = int(action_id)
        if not 0 <= action_id < self.agent.n_actions:
            raise ValueError("action_id is outside the valid action range")

        head_values = self.agent.q_head_values(obs)
        total_values = np.asarray(self.agent.q_values(obs), dtype=np.float64)

        if not isinstance(head_values, dict):
            raise TypeError("q_head_values must return a dictionary")

        missing = set(self.head_names) - set(head_values)
        if missing:
            raise ValueError(f"Missing Q-heads: {sorted(missing)}")

        contributions = {}
        for name in self.head_names:
            values = np.asarray(head_values[name], dtype=np.float64)

            if values.shape != (self.agent.n_actions,):
                raise ValueError(
                    f"Q-head '{name}' has shape {values.shape}; "
                    f"expected ({self.agent.n_actions},)"
                )
            if not np.isfinite(values).all():
                raise ValueError(f"Q-head '{name}' contains non-finite values")

            value = float(values[action_id])
            contributions[name] = {
                "q_value": value,
                "reward_units": value / self.reward_scale,
                "impact": (
                    "positive" if value > 0
                    else "negative" if value < 0
                    else "neutral"
                ),
            }

        if total_values.shape != (self.agent.n_actions,):
            raise ValueError("Total Q-values have an unexpected shape")
        if not np.isfinite(total_values[action_id]):
            raise ValueError("Selected action has a non-finite total Q-value")

        total_q = float(total_values[action_id])
        contribution_sum = sum(
            item["q_value"] for item in contributions.values()
        )

        if not np.isclose(contribution_sum, total_q, rtol=1e-4, atol=1e-5):
            raise RuntimeError(
                "Q-head contributions do not sum to total Q-value: "
                f"{contribution_sum} != {total_q}"
            )

        return {
            "action_id": action_id,
            "total_q": total_q,
            "total_q_reward_units": total_q / self.reward_scale,
            "head_contributions": contributions,
            "contribution_sum": contribution_sum,
            "reward_scale": self.reward_scale,
            "method": "DQN Q-head decomposition",
        }
