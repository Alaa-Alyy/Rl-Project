"""Adapter so a trained MaskablePPO plugs into Member 2's evaluation code (policy.predict(obs, mask) -> int)."""
from __future__ import annotations

import numpy as np


class PPOPolicy:
    """``predict(obs, mask)`` follows the shared policy interface.

    use_mask=True  (standard): the environment's mask is passed to MaskablePPO, so invalid actions have
                    probability exactly 0 (deterministic = arg-max of the masked logits).
    use_mask=False (ablation): the policy is shown all 80 actions as available (mask ignored).
    The policy only ever receives the observation and the mask - never ``info["hidden"]``.
    """

    def __init__(self, model, deterministic: bool = True, use_mask: bool = True):
        self.model = model
        self.deterministic = deterministic
        self.use_mask = use_mask

    def reset(self) -> None:
        pass

    def predict(self, obs, mask) -> int:
        masks = np.asarray(mask, dtype=bool) if self.use_mask else None
        action, _ = self.model.predict(obs, action_masks=masks, deterministic=self.deterministic)
        return int(np.asarray(action).reshape(-1)[0])
