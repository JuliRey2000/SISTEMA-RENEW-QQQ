"""Encoder Temporal Fusion Transformer reducido (Sección 9.1 de la spec).

1. Embedding lineal por variable: cada feature escalar -> R^d.
2. Red de Selección de Variables (VSN): una GRN por variable y otra GRN sobre
   la concatenación aplanada que produce pesos softmax v_t por vela; la salida
   es sum_j v_{t,j} GRN_j(e_{t,j}). Los pesos permiten leer qué indicadores el
   modelo suprime en cada régimen.
3. LSTM causal con GateAddNorm respecto a la entrada.
4. Atención multicabeza interpretable: Q y K por cabeza, V compartido entre
   cabezas y media de cabezas, con máscara causal, de modo que la matriz de
   atención media es directamente interpretable.
5. GRN posición a posición y GateAddNorm final contra la salida del LSTM.
Sin covariables estáticas: un solo activo.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from src.models.layers import GateAddNorm, GatedResidualNetwork


class VariableSelectionNetwork(nn.Module):
    def __init__(self, n_vars: int, d_model: int, dropout: float = 0.0):
        super().__init__()
        self.n_vars, self.d_model = n_vars, d_model
        self.emb_weight = nn.Parameter(torch.randn(n_vars, d_model) * 0.1)
        self.emb_bias = nn.Parameter(torch.zeros(n_vars, d_model))
        self.var_grns = nn.ModuleList([GatedResidualNetwork(d_model, d_model, d_model, dropout) for _ in range(n_vars)])
        self.weight_grn = GatedResidualNetwork(n_vars * d_model, d_model, n_vars, dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedded = x.unsqueeze(-1) * self.emb_weight + self.emb_bias  # (B, L, n_vars, d)
        flat = embedded.flatten(start_dim=-2)  # (B, L, n_vars * d)
        weights = torch.softmax(self.weight_grn(flat), dim=-1)  # (B, L, n_vars)
        processed = torch.stack([grn(embedded[..., j, :]) for j, grn in enumerate(self.var_grns)], dim=-2)
        out = (weights.unsqueeze(-1) * processed).sum(dim=-2)
        return out, weights


class InterpretableMultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        # d_k = d_model // n_heads: con una división inexacta el modelo se construía igual,
        # perdiendo silenciosamente las dimensiones del resto en cada cabeza.
        if n_heads <= 0 or d_model % n_heads != 0:
            raise ValueError(f"d_model debe ser divisible por n_heads; se recibió d_model={d_model}, n_heads={n_heads}")
        self.n_heads, self.d_k = n_heads, d_model // n_heads
        self.q_proj = nn.ModuleList([nn.Linear(d_model, self.d_k) for _ in range(n_heads)])
        self.k_proj = nn.ModuleList([nn.Linear(d_model, self.d_k) for _ in range(n_heads)])
        self.v_proj = nn.Linear(d_model, self.d_k)  # valor compartido entre cabezas
        self.out = nn.Linear(self.d_k, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        v = self.v_proj(x)
        heads, attns = [], []
        for h in range(self.n_heads):
            scores = self.q_proj[h](x) @ self.k_proj[h](x).transpose(-1, -2) / math.sqrt(self.d_k)
            scores = scores.masked_fill(mask, float("-inf"))
            attn = self.dropout(torch.softmax(scores, dim=-1))
            heads.append(attn @ v)
            attns.append(attn)
        out = self.out(torch.stack(heads, dim=0).mean(dim=0))
        return out, torch.stack(attns, dim=1)


class TFTEncoder(nn.Module):
    def __init__(self, n_vars: int, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.vsn = VariableSelectionNetwork(n_vars, d_model, dropout)
        self.lstm = nn.LSTM(d_model, d_model, batch_first=True)
        self.gate_lstm = GateAddNorm(d_model, dropout)
        self.attention = InterpretableMultiHeadAttention(d_model, n_heads, dropout)
        self.gate_attention = GateAddNorm(d_model, dropout)
        self.positionwise = GatedResidualNetwork(d_model, d_model, d_model, dropout)
        self.gate_out = GateAddNorm(d_model, dropout)

    def forward(self, x_num: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        selected, vsn_weights = self.vsn(x_num)
        lstm_out, _ = self.lstm(selected)
        h = self.gate_lstm(lstm_out, selected)
        L = x_num.size(1)
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=x_num.device), diagonal=1)
        attended, _ = self.attention(h, causal)
        h2 = self.gate_attention(attended, h)
        h3 = self.positionwise(h2)
        return self.gate_out(h3, h), vsn_weights
