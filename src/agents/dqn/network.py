"""Q-network with a shared trunk and one Q-head per reward component.

Q_total(s, a) = sum_h Q_h(s, a). Member 6 reads Q_h directly for reward decomposition
and runs SHAP on `forward` (obs -> Q_total) or on a single head via `head_q`.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class DecomposedQNetwork(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, n_heads: int = 3, hidden=(256, 256), head_hidden: int = 128):
        super().__init__()
        layers, d = [], obs_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.trunk = nn.Sequential(*layers)
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(d, head_hidden), nn.ReLU(), nn.Linear(head_hidden, n_actions))
            for _ in range(n_heads)])
        self.n_actions, self.n_heads = n_actions, n_heads

    def head_q(self, x: torch.Tensor) -> torch.Tensor:
        """(B, obs_dim) -> (B, n_heads, n_actions)."""
        z = self.trunk(x)
        return torch.stack([h(z) for h in self.heads], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, obs_dim) -> total Q, (B, n_actions)."""
        return self.head_q(x).sum(dim=1)
