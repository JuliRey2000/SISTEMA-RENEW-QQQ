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
        use_text: bool = True,
    ):
        super().__init__()
        self.n_segments = n_segments
        self.use_text = use_text
        self.tft = TFTEncoder(n_vars, d_model, n_heads, dropout)
        # Sin texto (`news.enabled: false`) el modelo es solo el TFT y los cabezales.
        self.text = TextBranch(d_emb, d_model, text_window, d_att_text, n_segments=n_segments) if use_text else None
        self.fusion = TextTimeCrossAttention(d_model, n_heads, dropout) if use_text else None
        self.heads = MultiHorizonHeads(d_model, n_horizons, dropout)

    def forward(
        self,
        x_num: torch.Tensor,
        text_emb: torch.Tensor,
        text_mask: torch.Tensor,
        text_known: torch.Tensor,
        text_weight: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Pasada completa. Las tres lecturas de la compuerta que se devuelven son diagnóstico puro.

        La compuerta `g` tiene forma (B, L, d): un valor por muestra, posición de
        consulta y dimensión. Como solo `fused[:, -1]` llega a los cabezales, la
        compuerta que corresponde a la predicción es la de la última posición:

        - `gate_mean`: media de `g[:, -1]` sobre el lote y las dimensiones. Es la
          compuerta de la vela que se predice y la que se registra como
          `text_gate_mean`.
        - `gate_sample`: media de `g[:, -1]` por muestra, forma (B,). Alimenta la
          columna `gate` de `oos_predictions.parquet` y la figura de la compuerta
          en el tiempo, así que también corresponde a la predicción.
        - `gate_mean_all_positions`: media de `g` sobre las L posiciones de
          consulta, la lectura literal de la spec §9.3. Se conserva como
          diagnóstico secundario: incluye L-1 posiciones que el modelo no usa
          para predecir.

        Ninguna de las tres participa en el flujo de gradiente (van con `detach`).

        Con `use_text=False` los argumentos de texto se ignoran, la predicción sale de
        `H[:, -1]` y las tres lecturas de la compuerta valen 0.
        """
        H, vsn_weights = self.tft(x_num)
        if not self.use_text:
            zero = H.new_zeros(())
            return {
                "pred": self.heads(H[:, -1]),
                "gate_mean": zero,
                "gate_sample": H.new_zeros(H.shape[0]),
                "gate_mean_all_positions": zero,
                "vsn_weights": vsn_weights,
                "article_attn": None,
                "cross_attn": None,
            }
        T, article_attn = self.text(text_emb, text_mask, text_known, weight=text_weight)
        fused, gate, cross_attn = self.fusion(H, T)
        # Este corte a la última posición de consulta es lo que sostiene la causalidad de la
        # fusión: TextTimeCrossAttention no lleva máscara causal, y solo la vela t tiene todos
        # los tokens de texto ([t-M+1, t]) en su pasado. Consumir cualquier otra posición de
        # `fused` exigiría una attn_mask (ver el docstring de TextTimeCrossAttention).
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
        use_text=bool(cfg.news.get("enabled", True)),
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
