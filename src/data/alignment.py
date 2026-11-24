"""Alineación de artículos a la vela intradiaria exacta con D7 y S=4 segmentos (Sección 9 de la spec).

Regla D7 (sin fuga de información futura para artículos sin hora):
- Si `time_known == 1`: `ts_effective = ts_utc`.
- Si `time_known == 0`: `ts_effective = fecha D (ET) 23:59:59 ET` (final del día
  calendario en Nueva York). Así un artículo con solo fecha D cae siempre en la
  primera vela de la sesión siguiente y nunca en una vela de la sesión D.

La vela asignada es la primera con `ts_close > ts_effective` (`searchsorted` por
la derecha). El segmento combina categoría (`company`, `macro`) y horario (`in`, `off`):
`segment` en {`company_in`, `company_off`, `macro_in`, `macro_off`}.
"""
from __future__ import annotations

import argparse
import logging
import os

import numpy as np
import pandas as pd

from src.config import data_paths, load_config
from src.data.calendar import NY_TZ, build_rth_grid

log = logging.getLogger(__name__)
SEGMENTS_4 = ("company_in", "company_off", "macro_in", "macro_off")


def _to_ns(series: pd.Series) -> np.ndarray:
    """Timestamps tz-aware -> enteros ns desde epoch en UTC (compatible pandas 2 y 3)."""
    return series.dt.tz_convert("UTC").dt.as_unit("ns").astype("int64").to_numpy()


def compute_effective_timestamp(ts_utc: pd.Series, time_known: pd.Series) -> pd.Series:
    """Implementa D7: `ts_utc` si `time_known == 1`, o `fecha D 23:59:59 ET` en UTC si `time_known == 0`."""
    ts_utc = pd.to_datetime(ts_utc, utc=True)
    known_mask = time_known.astype("int8") == 1
    if known_mask.all():
        return ts_utc.copy()

    # Para filas con time_known == 0:
    # - Si vienen de una fecha pura 'YYYY-MM-DD' parseada en UTC (00:00:00 UTC), la fecha calendario D es ts_utc.dt.date.
    # - En otro caso (p. ej. 00:00:00 ET en NYT), la fecha calendario D en Nueva York es ts_et.dt.date.
    ts_et = ts_utc.dt.tz_convert(NY_TZ)
    is_utc_midnight = (ts_utc.dt.hour == 0) & (ts_utc.dt.minute == 0) & (ts_utc.dt.second == 0)
    cal_date_str = np.where(
        is_utc_midnight,
        ts_utc.dt.strftime("%Y-%m-%d"),
        ts_et.dt.strftime("%Y-%m-%d"),
    )
    eod_naive = pd.to_datetime(pd.Series(cal_date_str, index=ts_utc.index) + " 23:59:59")
    eod_utc = eod_naive.dt.tz_localize(NY_TZ, ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC")
    return ts_utc.where(known_mask, eod_utc)


def align_news(news: pd.DataFrame, grid: pd.DataFrame, bar_minutes: int = 30) -> pd.DataFrame:
    grid = grid.sort_values("ts_close").reset_index(drop=True)
    closes_ns = _to_ns(grid["ts_close"])

    df = news.copy()
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
    df["time_known"] = df["time_known"].astype("int8") if "time_known" in df.columns else np.int8(1)
    if "category" not in df.columns:
        df["category"] = "company"
    else:
        df["category"] = df["category"].astype(str).replace({"macro_av": "macro"})
    if "source" not in df.columns:
        df["source"] = "fnspid"
    if "entity_weight" not in df.columns:
        df["entity_weight"] = np.float32(1.0)
    else:
        df["entity_weight"] = df["entity_weight"].astype("float32")

    df["ts_effective"] = compute_effective_timestamp(df["ts_utc"], df["time_known"])
    # Un NaT (y cualquier artículo anterior a la rejilla) caería en la primera vela de la
    # rejilla como si fuera una noticia fuera de horario de ese día.
    first_open_ns = int(closes_ns[0]) - int(pd.Timedelta(minutes=bar_minutes).value) if len(closes_ns) else 0
    before_grid = df["ts_effective"].isna() | (df["ts_effective"] < pd.Timestamp(first_open_ns, tz="UTC") - pd.Timedelta(days=4))
    if before_grid.any():
        log.warning("Descartados %d artículos sin fecha o anteriores al inicio de la rejilla", int(before_grid.sum()))
        df = df.loc[~before_grid].reset_index(drop=True)
    t_ns = _to_ns(df["ts_effective"])
    pos = np.searchsorted(closes_ns, t_ns, side="right")  # primera vela con ts_close > ts_effective
    keep = pos < len(closes_ns)
    pos_kept = pos[keep]
    bar_ns = int(pd.Timedelta(minutes=bar_minutes).value)
    in_market = ((closes_ns[pos_kept] - bar_ns) <= t_ns[keep]) & (df.loc[keep, "time_known"].to_numpy() == 1)

    kept = df.loc[keep, ["article_id", "ts_utc", "ts_effective", "time_known", "category", "source", "entity_weight"]].reset_index(drop=True)
    kept["ts_close"] = grid["ts_close"].iloc[pos_kept].reset_index(drop=True)
    suffix = np.where(in_market, "_in", "_off")
    kept["segment"] = kept["category"].astype(str) + suffix
    dropped = int((~keep).sum())
    if dropped:
        log.info("Descartados %d artículos posteriores al último cierre de la rejilla", dropped)
    cols = ["article_id", "ts_utc", "ts_effective", "ts_close", "segment", "time_known", "category", "source", "entity_weight"]
    return kept[cols]


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description="Alinea news_all.parquet (o news_ndx.parquet) a la rejilla RTH")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    cfg = load_config(args.config, args.overrides)
    paths = data_paths(cfg)
    if not paths.news_all.exists():
        raise FileNotFoundError(f"No existe {paths.news_all}; ejecuta antes `python -m src.data.corpus`")
    src_path = paths.news_all
    want_cols = ["article_id", "ts_utc", "time_known", "category", "source", "entity_weight"]
    news_full = pd.read_parquet(src_path)
    news = news_full[[c for c in want_cols if c in news_full.columns]]
    grid = build_rth_grid(cfg.data.start, cfg.data.end, cfg.data.bar_minutes)
    aligned = align_news(news, grid, cfg.data.bar_minutes)
    tmp_path = paths.news_aligned.with_name(paths.news_aligned.name + ".tmp")
    paths.news_aligned.parent.mkdir(parents=True, exist_ok=True)
    aligned.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, paths.news_aligned)
    share_in = float(aligned["segment"].str.endswith("_in").mean()) if len(aligned) else 0.0
    log.info(
        "Escrito %s: %d artículos, %.1f%% en horario, %.1f%% con hora conocida",
        paths.news_aligned, len(aligned), 100 * share_in, 100 * float(aligned["time_known"].mean()) if len(aligned) else 0.0,
    )
    return aligned


if __name__ == "__main__":
    main()
