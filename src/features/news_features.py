"""Features escalares de noticias por vela y segmento (Sección 7.4 / Fase 8, S=4 segmentos).

Para cada vela y cada segmento s en {company_in, company_off, macro_in, macro_off},
con score = p_pos - p_neg:
- n_s (conteo, opcionalmente normalizado por régimen de fuente)
- sent_mean_s (media ponderada por `entity_weight` del score, 0 si no hay artículos)
- known_frac_s (fracción con hora conocida)
- sent_ewm_s (media exponencial de sent_mean_s con vida media `halflife` velas, causal)
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.features.dataset import SEGMENTS

log = logging.getLogger(__name__)

NEWS_FEATURE_COLUMNS = [
    *(f"n_{s}" for s in SEGMENTS),
    *(f"sent_mean_{s}" for s in SEGMENTS),
    *(f"known_frac_{s}" for s in SEGMENTS),
    *(f"sent_ewm_{s}" for s in SEGMENTS),
]

# Cobertura mínima de `probs` sobre los artículos alineados. El merge es `inner`: los
# artículos sin fila en probs.parquet (por ejemplo si la sesión de embeddings se cortó y
# el parquet quedó corto) desaparecerían de estas features, pero seguirían en `art_idx`
# alimentando la rama de texto. Un descuadre así es casi imposible de diagnosticar, así
# que se exige cobertura prácticamente total y se falla en caso contrario.
MIN_PROBS_COVERAGE = 0.99
_LEGACY_SEG_MAP = {"in": "company_in", "off": "company_off"}


def normalize_counts_by_regime(
    counts: pd.Series,
    ts_close: pd.Series,
    switchover_date: str = "2024-01-01",
    window: int = 65,
) -> pd.Series:
    """Normalización causal rodante dentro de cada régimen de fuente (`< switchover_date` vs `>= switchover_date`)."""
    ts_utc = pd.to_datetime(ts_close, utc=True)
    t_switch = pd.Timestamp(switchover_date, tz="UTC")
    out = pd.Series(0.0, index=counts.index, dtype=float)
    for mask in (ts_utc < t_switch, ts_utc >= t_switch):
        if not mask.any():
            continue
        sub = counts.loc[mask].astype(float)
        roll_mean = sub.rolling(window, min_periods=1).mean()
        roll_std = sub.rolling(window, min_periods=1).std(ddof=0).replace(0.0, 1.0).fillna(1.0)
        out.loc[mask] = (sub - roll_mean) / roll_std
    return out


def compute_news_features(
    aligned: pd.DataFrame,
    probs: pd.DataFrame,
    grid_ts_close: pd.Series,
    halflife: int = 13,
    normalize_counts_by_source: bool = False,
    switchover_date: str = "2024-01-01",
) -> pd.DataFrame:
    duplicated = probs["article_id"].duplicated()
    if duplicated.any():
        primero = probs.loc[duplicated, "article_id"].iloc[0]
        raise ValueError(
            f"probs contiene article_id duplicados ({int(duplicated.sum())} filas repetidas; "
            f"primero: {primero}); el merge multiplicaría artículos en las features de noticias"
        )
    df = aligned.merge(probs[["article_id", "p_pos", "p_neg"]], on="article_id", how="inner")
    coverage = len(df) / len(aligned) if len(aligned) else 1.0
    log.info("Cobertura de probs sobre artículos alineados: %.4f (%d de %d)", coverage, len(df), len(aligned))
    if coverage < MIN_PROBS_COVERAGE:
        raise ValueError(
            f"Cobertura de probs insuficiente: {coverage:.4f} < {MIN_PROBS_COVERAGE} "
            f"({len(df)} de {len(aligned)} artículos alineados tienen probabilidades). "
            f"Vuelve a ejecutar src.data.embeddings para completar probs.parquet"
        )
    grid_index = pd.DatetimeIndex(grid_ts_close)
    out = pd.DataFrame(index=grid_index)
    if df.empty:
        for col in NEWS_FEATURE_COLUMNS:
            out[col] = 0.0
        return out[NEWS_FEATURE_COLUMNS].reset_index(drop=True)

    df = df.copy()
    df["segment"] = df["segment"].astype(str).replace(_LEGACY_SEG_MAP)
    df["score"] = df["p_pos"].astype(float) - df["p_neg"].astype(float)
    weights = df["entity_weight"].astype(float) if "entity_weight" in df.columns else pd.Series(1.0, index=df.index)
    df["weight"] = np.maximum(weights, 1e-6)
    df["weighted_score"] = df["score"] * df["weight"]

    agg = (
        df.groupby(["ts_close", "segment"])
        .agg(
            n=("article_id", "size"),
            w_score_sum=("weighted_score", "sum"),
            w_sum=("weight", "sum"),
            known_frac=("time_known", "mean"),
        )
        .unstack("segment")
    )
    agg = agg.reindex(grid_index)

    for seg in SEGMENTS:
        n = agg[("n", seg)] if ("n", seg) in agg.columns else pd.Series(np.nan, index=grid_index)
        w_score = agg[("w_score_sum", seg)] if ("w_score_sum", seg) in agg.columns else pd.Series(np.nan, index=grid_index)
        w_sum = agg[("w_sum", seg)] if ("w_sum", seg) in agg.columns else pd.Series(np.nan, index=grid_index)
        known = agg[("known_frac", seg)] if ("known_frac", seg) in agg.columns else pd.Series(np.nan, index=grid_index)

        sent = (w_score / w_sum.replace(0.0, np.nan)).fillna(0.0).astype(float)
        n_clean = n.fillna(0.0).astype(float)
        if normalize_counts_by_source and seg.startswith("company_"):
            n_clean = normalize_counts_by_regime(n_clean, pd.Series(grid_index, index=grid_index), switchover_date=switchover_date)
        out[f"n_{seg}"] = n_clean
        out[f"sent_mean_{seg}"] = sent
        out[f"known_frac_{seg}"] = known.fillna(0.0).astype(float)
        out[f"sent_ewm_{seg}"] = out[f"sent_mean_{seg}"].ewm(halflife=halflife, adjust=False).mean()

    return out[NEWS_FEATURE_COLUMNS].reset_index(drop=True)
