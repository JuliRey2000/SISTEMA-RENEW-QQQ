"""Features escalares de noticias por vela y segmento (Sección 7.4 de la spec).

Para cada vela y cada segmento s en {in, off}, con score = p_pos - p_neg:
n_s (conteo), sent_mean_s (media del score, 0 si no hay artículos),
known_frac_s (fracción con hora conocida) y sent_ewm_s (media exponencial de
sent_mean_s con vida media `halflife` velas, causal). Esta es la separación
cuantitativa entre sentimiento en horario operativo y fuera de él en la rama
numérica.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NEWS_FEATURE_COLUMNS = [
    "n_in", "n_off", "sent_mean_in", "sent_mean_off",
    "known_frac_in", "known_frac_off", "sent_ewm_in", "sent_ewm_off",
]


def compute_news_features(aligned: pd.DataFrame, probs: pd.DataFrame, grid_ts_close: pd.Series, halflife: int = 13) -> pd.DataFrame:
    df = aligned.merge(probs[["article_id", "p_pos", "p_neg"]], on="article_id", how="inner")
    df["score"] = df["p_pos"].astype(float) - df["p_neg"].astype(float)
    agg = (
        df.groupby(["ts_close", "segment"])
        .agg(n=("article_id", "size"), sent_mean=("score", "mean"), known_frac=("time_known", "mean"))
        .unstack("segment")
    )
    grid_index = pd.DatetimeIndex(grid_ts_close)
    agg = agg.reindex(grid_index)
    out = pd.DataFrame(index=grid_index)
    for seg in ("in", "off"):
        n = agg[("n", seg)] if ("n", seg) in agg.columns else pd.Series(np.nan, index=grid_index)
        sent = agg[("sent_mean", seg)] if ("sent_mean", seg) in agg.columns else pd.Series(np.nan, index=grid_index)
        known = agg[("known_frac", seg)] if ("known_frac", seg) in agg.columns else pd.Series(np.nan, index=grid_index)
        out[f"n_{seg}"] = n.fillna(0.0).astype(float)
        out[f"sent_mean_{seg}"] = sent.fillna(0.0).astype(float)
        out[f"known_frac_{seg}"] = known.fillna(0.0).astype(float)
        out[f"sent_ewm_{seg}"] = out[f"sent_mean_{seg}"].ewm(halflife=halflife, adjust=False).mean()
    return out[NEWS_FEATURE_COLUMNS].reset_index(drop=True)
