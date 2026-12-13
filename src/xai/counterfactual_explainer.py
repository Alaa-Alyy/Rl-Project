"""Counterfactual and feature-ablation explanations for DQN decisions.

All perturbations use observable environment features only.
The valid-action mask is held fixed during every comparison.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np


class CounterfactualExplainer:
    """Find observable feature changes that alter the DQN greedy action."""

    def __init__(
        self,
        agent: Any,
        feature_names: Sequence[str],
        background_observations: np.ndarray,
    ):
        if not callable(getattr(agent, "q_values", None)):
            raise TypeError("agent must expose q_values(observation, action_mask)")

        self.agent = agent
        self.feature_names = list(feature_names)
        self.background = np.asarray(
            background_observations, dtype=np.float32
        )

        if self.background.ndim != 2 or self.background.shape[0] == 0:
            raise ValueError("background_observations must be a non-empty 2D array")
        if self.background.shape[1] != len(self.feature_names):
            raise ValueError("Feature names count does not match observations")
        if not np.isfinite(self.background).all():
            raise ValueError("Background contains non-finite values")

        self.baseline = self.background.mean(axis=0)

    def _validate(
        self,
        observation: np.ndarray,
        action_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        obs = np.asarray(observation, dtype=np.float32)
        mask = np.asarray(action_mask, dtype=bool)

        if obs.ndim != 1 or obs.size != len(self.feature_names):
            raise ValueError("observation has an invalid shape")
        if not np.isfinite(obs).all():
            raise ValueError("observation contains non-finite values")
        if mask.ndim != 1 or not mask.any():
            raise ValueError("action_mask must be 1D with at least one valid action")
        if not np.all((obs >= 0.0) & (obs <= 1.0)):
            raise ValueError("Observation features must be in [0, 1]")

        return obs.copy(), mask

    def _q_values(
        self,
        observation: np.ndarray,
        mask: np.ndarray,
    ) -> np.ndarray:
        values = np.asarray(
            self.agent.q_values(observation, mask),
            dtype=np.float64,
        )
        if values.ndim != 1 or values.size != mask.size:
            raise ValueError("Agent returned Q-values with an invalid shape")
        if not np.isfinite(values[mask]).all():
            raise ValueError("Valid actions have non-finite Q-values")
        return values

    def explain(
        self,
        observation: np.ndarray,
        action_mask: np.ndarray,
        top_features: Sequence[Mapping[str, Any]],
        max_features: int = 10,
    ) -> dict:
        """Search one-feature counterfactuals, preferring the smallest change."""
        obs, mask = self._validate(observation, action_mask)
        original_q = self._q_values(obs, mask)
        original_action = int(np.argmax(original_q))

        candidates = []
        seen = set()

        for item in list(top_features)[:max_features]:
            name = item.get("feature")
            if name not in self.feature_names:
                continue

            index = self.feature_names.index(name)
            current = float(obs[index])

            # Candidate values come from the observed background distribution.
            values = np.quantile(
                self.background[:, index],
                [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0],
            )
            values = np.unique(
                np.clip(
                    np.concatenate((values, [0.0, 1.0, self.baseline[index]])),
                    0.0,
                    1.0,
                )
            )

            for candidate_value in values:
                candidate_value = float(candidate_value)
                if np.isclose(candidate_value, current, atol=1e-6):
                    continue

                changed_obs = obs.copy()
                changed_obs[index] = candidate_value
                changed_q = self._q_values(changed_obs, mask)
                changed_action = int(np.argmax(changed_q))

                if changed_action != original_action:
                    distance = abs(candidate_value - current)
                    key = (index, round(candidate_value, 6))
                    if key not in seen:
                        seen.add(key)
                        candidates.append({
                            "feature": name,
                            "feature_index": index,
                            "original_value": current,
                            "counterfactual_value": candidate_value,
                            "change": candidate_value - current,
                            "distance": distance,
                            "counterfactual_action": changed_action,
                            "counterfactual_q_value": float(
                                changed_q[changed_action]
                            ),
                        })

        candidates.sort(key=lambda item: item["distance"])

        if not candidates:
            return {
                "found": False,
                "original_action": original_action,
                "counterfactual_action": None,
                "message": (
                    "No single-feature counterfactual was found among the "
                    "tested SHAP features and background values."
                ),
                "candidates_tested": len(seen),
            }

        best = candidates[0]
        return {
            "found": True,
            "original_action": original_action,
            "counterfactual_action": best["counterfactual_action"],
            "feature_change": best,
            "message": (
                f"If {best['feature']} changed from "
                f"{best['original_value']:.3f} to "
                f"{best['counterfactual_value']:.3f}, "
                f"the policy would select action "
                f"{best['counterfactual_action']} instead."
            ),
            "candidates_tested": len(seen),
        }

    def deletion_test(
        self,
        observation: np.ndarray,
        action_mask: np.ndarray,
        top_features: Sequence[Mapping[str, Any]],
        top_k: int = 5,
    ) -> dict:
        """Ablate top SHAP features using background means and measure action change."""
        obs, mask = self._validate(observation, action_mask)
        original_q = self._q_values(obs, mask)
        original_action = int(np.argmax(original_q))

        ablated_obs = obs.copy()
        removed = []

        for item in list(top_features)[:top_k]:
            name = item.get("feature")
            if name not in self.feature_names:
                continue

            index = self.feature_names.index(name)
            old_value = float(ablated_obs[index])
            reference_value = float(self.baseline[index])

            ablated_obs[index] = reference_value
            removed.append({
                "feature": name,
                "original_value": old_value,
                "reference_value": reference_value,
            })

        ablated_q = self._q_values(ablated_obs, mask)
        ablated_action = int(np.argmax(ablated_q))

        return {
            "original_action": original_action,
            "ablated_action": ablated_action,
            "action_changed": ablated_action != original_action,
            "ablated_features": removed,
            "features_ablated": len(removed),
            "original_q_value": float(original_q[original_action]),
            "ablated_q_value": float(ablated_q[ablated_action]),
            "method": "SHAP top-feature mean ablation",
        }
