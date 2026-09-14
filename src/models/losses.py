"""Pérdida multitarea: Huber ponderada con Uncertainty Weighting (Kendall et al., 2018).

Con s_h = log sigma_h^2 aprendible por horizonte:
    L = sum_h [ exp(-s_h) * w_h * Huber_delta(y_h_hat, y_h) + s_h / 2 ]
El primer término reduce el peso de la tarea más ruidosa; el segundo evita
que s_h crezca sin límite. Las muestras sintéticas del GAN se ponderan por
lambda_syn para que actúen como regularización y no como señal principal.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class UncertaintyWeightedHuber(nn.Module):
    def __init__(self, n_tasks: int = 2, base_weights=(1.0, 1.0), delta: float = 1.0, lambda_syn: float = 0.3):
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(n_tasks))
        self.register_buffer("base_weights", torch.tensor(base_weights, dtype=torch.float32))
        self.delta, self.lambda_syn = delta, lambda_syn

    def forward(self, pred: torch.Tensor, target: torch.Tensor, is_synthetic: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        per_sample = F.huber_loss(pred.float(), target.float(), reduction="none", delta=self.delta)  # (B, T)
        if is_synthetic is not None:
            weight = torch.ones(per_sample.size(0), dtype=per_sample.dtype, device=per_sample.device)
            weight[is_synthetic.bool()] = self.lambda_syn
            per_sample = per_sample * weight.unsqueeze(-1)
        task = per_sample.mean(dim=0)  # (T,)
        total = (torch.exp(-self.log_vars) * self.base_weights * task + 0.5 * self.log_vars).sum()
        return total, task.detach()
