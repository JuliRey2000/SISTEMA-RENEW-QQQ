"""Bloques base del Temporal Fusion Transformer (Lim et al., 2021).

GLU(x) = (W_a x + b_a) ⊙ σ(W_b x + b_b): compuerta lineal que permite al
modelo anular un bloque entero cuando no aporta.

GRN(x, c) = LayerNorm(skip(x) + GLU(W_2 ELU(W_1 x + W_3 c + b_1) + b_2)):
red residual con compuerta; es la unidad no lineal de todo el TFT. El
contexto c es opcional (aquí no hay covariables estáticas, Sección 9.1).

GateAddNorm(x, skip) = LayerNorm(skip + GLU(x)): salto con compuerta.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class GatedLinearUnit(nn.Module):
    def __init__(self, d_in: int, d_out: int, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_in, 2 * d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.fc(self.dropout(x)).chunk(2, dim=-1)
        return a * torch.sigmoid(b)


class GatedResidualNetwork(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, d_out: int, dropout: float = 0.0, d_context: int | None = None):
        super().__init__()
        self.skip = nn.Linear(d_in, d_out, bias=False) if d_in != d_out else nn.Identity()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc_context = nn.Linear(d_context, d_hidden, bias=False) if d_context else None
        self.fc2 = nn.Linear(d_hidden, d_hidden)
        self.glu = GatedLinearUnit(d_hidden, d_out, dropout)
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        h = self.fc1(x)
        if context is not None and self.fc_context is not None:
            h = h + self.fc_context(context)
        h = self.fc2(F.elu(h))
        return self.norm(self.skip(x) + self.glu(h))


class GateAddNorm(nn.Module):
    def __init__(self, d: int, dropout: float = 0.0):
        super().__init__()
        self.glu = GatedLinearUnit(d, d, dropout)
        self.norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return self.norm(skip + self.glu(x))
