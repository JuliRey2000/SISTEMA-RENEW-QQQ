"""Text-Time Cross-Modal Attention con compuerta (Sección 9.3 de la spec).

    Q = W_Q H (solo temporal),  K = W_K T,  V = W_V T (solo texto)
    C = softmax(Q K^T / sqrt(d_k)) V
    g = sigmoid(W_g [H ; C] + b_g)
    F = LayerNorm(H + g ⊙ C)

Los roles quedan garantizados por construcción: `nn.MultiheadAttention`
recibe H como query y T como key y value. La compuerta elemento a elemento
permite anular la señal de texto en periodos de ruido mediático; su media se
registra como `text_gate_mean` en cada época.
"""
from __future__ import annotations

import torch
from torch import nn


class TextTimeCrossAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.mha = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.gate = nn.Linear(2 * d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, H: torch.Tensor, T: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        C, attn = self.mha(query=H, key=T, value=T, need_weights=True, average_attn_weights=True)
        g = torch.sigmoid(self.gate(torch.cat([H, C], dim=-1)))
        F = self.norm(H + self.dropout(g * C))
        return F, g, attn
