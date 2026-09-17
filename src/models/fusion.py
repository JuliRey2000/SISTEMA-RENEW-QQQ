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
    """Atención cruzada texto-tiempo con compuerta.

    Precondición de causalidad: este módulo **no** lleva máscara causal. Toda
    posición de consulta de `H` atiende a los `2M` tokens de `T`, que cubren las
    velas `[t-M+1, t]` donde `t` es la última vela de la ventana. Por tanto el
    módulo solo es causal en la última posición de consulta: para ella todos los
    tokens de texto están en su pasado, mientras que una posición intermedia
    `i < L-1` ve tokens de velas posteriores a la suya, es decir información
    futura respecto a esa posición.

    El consumidor actual (`HybridModel`) respeta la precondición porque solo usa
    `fused[:, -1]`. Cualquier otro uso de la salida -promediar `F`, añadir una
    pérdida auxiliar en posiciones intermedias, reutilizar el módulo en otro
    ensamblado- rompe la causalidad y exige pasar una `attn_mask` a
    `nn.MultiheadAttention` que prohíba a cada consulta `i` los tokens de velas
    posteriores a la vela de `i`.
    """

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
