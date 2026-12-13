"""SHAP explanations for individual DQN action values.

Only observable environment observations are accepted. Hidden student state
must never be passed to this module.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import shap
import torch
from torch import nn


class _SingleActionQ(nn.Module):
    """Expose one action's total Q-value as a single-output model."""

    def __init__(self, q_network: nn.Module, action_id: int):
        super().__init__()
        self.q_network = q_network
        self.action_id = int(action_id)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        q_values = self.q_network(observations)
        return q_values[:, self.action_id:self.action_id + 1]


class ShapActionExplainer:
    """Explain one DQN action using SHAP DeepExplainer."""

    def __init__(
        self,
        agent,
        feature_names: Sequence[str],
        background_observations: np.ndarray,
        max_background: int = 32,
    ):
        if not hasattr(agent, "q_net") or not hasattr(agent, "device"):
            raise TypeError("agent must expose q_net and device")

        self.agent = agent
        self.device = agent.device
        self.feature_names = list(feature_names)

        background = np.asarray(background_observations, dtype=np.float32)

        if background.ndim != 2:
            raise ValueError("background_observations must have shape (N, obs_dim)")
        if background.shape[0] == 0:
            raise ValueError("background_observations cannot be empty")
        if background.shape[1] != len(self.feature_names):
            raise ValueError("Feature names count does not match observation dimension")
        if not np.isfinite(background).all():
            raise ValueError("Background observations contain non-finite values")
        if max_background < 1:
            raise ValueError("max_background must be at least 1")

        # Deterministic selection: no random sampling or hidden-state access.
        background = background[:max_background]

        self.background = torch.as_tensor(
            background, dtype=torch.float32, device=self.device
        )

        self.q_network = agent.q_net
        self.was_training = self.q_network.training
        self.q_network.eval()

    def explain(
        self,
        observation: np.ndarray,
        action_id: int,
        top_k: int = 10,
    ) -> dict:
        """Return SHAP values and the most influential observable features."""

        obs = np.asarray(observation, dtype=np.float32)

        if obs.ndim != 1:
            raise ValueError("observation must be a one-dimensional vector")
        if obs.shape[0] != len(self.feature_names):
            raise ValueError("Observation dimension does not match feature names")
        if not np.isfinite(obs).all():
            raise ValueError("Observation contains non-finite values")
        if not 0 <= int(action_id) < self.agent.n_actions:
            raise ValueError("action_id is outside the valid action range")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        action_id = int(action_id)
        model = _SingleActionQ(self.q_network, action_id).to(self.device)
        model.eval()

        sample = torch.as_tensor(
            obs[None, :], dtype=torch.float32, device=self.device
        )

        explainer = shap.DeepExplainer(model, self.background)
        raw_values = explainer.shap_values(sample, check_additivity=False)

        # SHAP versions may return either an array or a list of arrays.
        if isinstance(raw_values, list):
            raw_values = raw_values[0]

        values = np.asarray(raw_values, dtype=np.float64)
        values = np.squeeze(values)

        if values.shape != obs.shape:
            raise RuntimeError(
                f"Unexpected SHAP output shape {values.shape}; "
                f"expected {obs.shape}"
            )

        with torch.no_grad():
            q_value = float(model(sample).item())

        base_value = np.asarray(explainer.expected_value).reshape(-1)
        base_value = float(base_value[0])

        ranked_indices = np.argsort(np.abs(values))[::-1][:top_k]

        top_features = [
            {
                "feature": self.feature_names[int(i)],
                "observation_value": float(obs[i]),
                "shap_value": float(values[i]),
                "impact": "positive" if values[i] > 0 else (
                    "negative" if values[i] < 0 else "neutral"
                ),
            }
            for i in ranked_indices
        ]

        return {
            "action_id": action_id,
            "q_value": q_value,
            "base_value": base_value,
            "shap_values": values.tolist(),
            "top_features": top_features,
            "feature_count": len(self.feature_names),
            "method": "SHAP DeepExplainer",
        }

    def close(self) -> None:
        """Restore the network's original training/evaluation mode."""
        self.q_network.train(self.was_training)
