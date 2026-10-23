"""Rama semántica: agregación ponderada por atención de artículos por vela y segmento (Sección 9.2 / Fase 8).

Para cada (vela m, segmento s en 0..S-1) con artículos e_1..e_K de FinBERT:
    e'_k = LayerNorm(e_k)
    s_k  = w^T tanh(W e'_k + b) + beta * time_known_k + gamma * log(weight_k)
    alpha = softmax enmascarado(s)
    E    = sum_k alpha_k e'_k
Un bucket vacío recibe el vector aprendible e_empty. Después T = W_p E +
seg_emb[s] + pos_emb[m], que distingue los S=4 segmentos (`company_in`,
`company_off`, `macro_in`, `macro_off`) y la antigüedad de la vela.
"""
from __future__ import annotations

import torch
from torch import nn


class ArticleAttentionPooling(nn.Module):
    def __init__(self, d_emb: int = 768, d_att: int = 128):
        super().__init__()
        self.norm = nn.LayerNorm(d_emb)
        self.W = nn.Linear(d_emb, d_att)
        self.w = nn.Linear(d_att, 1, bias=False)
        self.beta = nn.Parameter(torch.zeros(1))
        self.gamma = nn.Parameter(torch.zeros(1))
        self.e_empty = nn.Parameter(torch.zeros(d_emb))

    def forward(
        self,
        emb: torch.Tensor,
        mask: torch.Tensor,
        known: torch.Tensor,
        weight: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        e = self.norm(emb.float())
        scores = self.w(torch.tanh(self.W(e))).squeeze(-1) + self.beta * known.float()
        if weight is not None:
            log_w = torch.log(weight.float().clamp_min(1e-6))
            scores = scores + self.gamma * log_w
        else:
            scores = scores + self.gamma * 0.0
        scores = scores.masked_fill(~mask, -1e4)
        alpha = torch.softmax(scores, dim=-1) * mask.float()
        E = (alpha.unsqueeze(-1) * e).sum(dim=-2)  # (B, M, S, d_emb)
        empty = ~mask.any(dim=-1, keepdim=True)
        E = torch.where(empty, self.e_empty.expand_as(E), E)
        return E, alpha


class TextBranch(nn.Module):
    def __init__(self, d_emb: int, d_model: int, text_window: int, d_att: int = 128, n_segments: int = 4):
        super().__init__()
        self.n_segments = n_segments
        self.pool = ArticleAttentionPooling(d_emb, d_att)
        self.proj = nn.Linear(d_emb, d_model)
        self.seg_emb = nn.Embedding(n_segments, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(text_window, d_model))
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        emb: torch.Tensor,
        mask: torch.Tensor,
        known: torch.Tensor,
        weight: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        E, alpha = self.pool(emb, mask, known, weight=weight)
        B, M, S, _ = E.shape
        T = self.proj(E) + self.seg_emb.weight[:S].view(1, 1, S, -1) + self.pos_emb[:M].view(1, M, 1, -1)
        return self.norm(T).reshape(B, M * S, -1), alpha
