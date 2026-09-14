"""Cabezales de regresión multitarea: una GRN compartida y una salida lineal por horizonte."""
from __future__ import annotations

import torch
from torch import nn

from src.models.layers import GatedResidualNetwork


class MultiHorizonHeads(nn.Module):
    def __init__(self, d_model: int, n_horizons: int = 2, dropout: float = 0.1):
        super().__init__()
        self.shared = GatedResidualNetwork(d_model, d_model, d_model, dropout)
        self.outputs = nn.ModuleList([nn.Linear(d_model, 1) for _ in range(n_horizons)])

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        h = self.shared(f)
        return torch.cat([head(h) for head in self.outputs], dim=-1)
