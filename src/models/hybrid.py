"""Ensamblado end-to-end: TFT (Q) + rama de texto (K, V) + TTCA con gate + cabezales MTL."""
from __future__ import annotations

import torch
from torch import nn

from src.config import Config
from src.features.dataset import SEGMENTS
from src.models.fusion import TextTimeCrossAttention
from src.models.heads import MultiHorizonHeads
from src.models.text_branch import TextBranch
from src.models.tft import TFTEncoder


class HybridModel(nn.Module):
    def __init__(
        self,
        n_vars: int,
        d_model: int,
        n_heads: int,
        dropout: float,
        d_emb: int,
        text_window: int,
        d_att_text: int,
        n_horizons: int = 2,
        n_segments: int = len(SEGMENTS),
    ):
        super().__init__()
        self.n_segments = n_segments
        self.tft = TFTEncoder(n_vars, d_model, n_heads, dropout)
        self.text = TextBranch(d_emb, d_model, text_window, d_att_text, n_segments=n_segments)
        self.fusion = TextTimeCrossAttention(d_model, n_heads, dropout)
        self.heads = MultiHorizonHeads(d_model, n_horizons, dropout)

    def forward(
        self,
        x_num: torch.Tensor,
        text_emb: torch.Tensor,
        text_mask: torch.Tensor,
        text_known: torch.Tensor,
        text_weight: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Pasada completa. Las tres lecturas de la compuerta que se devuelven son diagnóstico puro."""
        H, vsn_weights = self.tft(x_num)
        T, article_attn = self.text(text_emb, text_mask, text_known, weight=text_weight)
        fused, gate, cross_attn = self.fusion(H, T)
        pred = self.heads(fused[:, -1])
        gate_last = gate[:, -1]
        return {
            "pred": pred,
            "gate_mean": gate_last.mean().detach(),
            "gate_sample": gate_last.mean(dim=-1).detach(),
            "gate_mean_all_positions": gate.mean().detach(),
            "vsn_weights": vsn_weights,
            "article_attn": article_attn,
            "cross_attn": cross_attn,
        }


def build_model(cfg: Config, n_vars: int, n_segments: int = len(SEGMENTS)) -> HybridModel:
    return HybridModel(
        n_vars=n_vars,
        d_model=cfg.model.d_model,
        n_heads=cfg.model.n_heads,
        dropout=cfg.model.dropout,
        d_emb=cfg.model.d_emb,
        text_window=cfg.news.text_window,
        d_att_text=cfg.model.d_att_text,
        n_segments=n_segments,
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
