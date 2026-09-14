"""Alineación de artículos a la vela intradiaria exacta (Sección 6.3 de la spec).

Regla única: la vela asignada es la primera con `ts_close > ts_utc`
(`searchsorted` por la derecha). El segmento es `in` si el artículo cae dentro
del intervalo de esa vela, `[ts_close - 30min, ts_close)`, y `off` en cualquier
otro caso: premercado, tras el cierre, fines de semana, festivos y filas con
fecha sin hora (00:00 UTC). Como la vela es estrictamente posterior a la
publicación, ningún artículo aporta información futura a su vela.

Uso: python -m src.data.alignment --config configs/colab.yaml
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from src.config import data_paths, load_config
from src.data.calendar import build_rth_grid

log = logging.getLogger(__name__)


def _to_ns(series: pd.Series) -> np.ndarray:
    """Timestamps tz-aware -> enteros ns desde epoch en UTC (compatible pandas 2 y 3)."""
    return series.dt.tz_convert("UTC").dt.as_unit("ns").astype("int64").to_numpy()


def align_news(news: pd.DataFrame, grid: pd.DataFrame, bar_minutes: int = 30) -> pd.DataFrame:
    grid = grid.sort_values("ts_close").reset_index(drop=True)
    closes_ns = _to_ns(grid["ts_close"])
    t_ns = _to_ns(news["ts_utc"])
    pos = np.searchsorted(closes_ns, t_ns, side="right")  # primera vela con ts_close > t
    keep = pos < len(closes_ns)
    pos_kept = pos[keep]
    bar_ns = int(pd.Timedelta(minutes=bar_minutes).value)
    in_market = (closes_ns[pos_kept] - bar_ns) <= t_ns[keep]

    kept = news.loc[keep, ["article_id", "ts_utc", "time_known"]].reset_index(drop=True)
    kept["ts_close"] = grid["ts_close"].iloc[pos_kept].reset_index(drop=True)
    kept["segment"] = np.where(in_market, "in", "off")
    kept["time_known"] = kept["time_known"].astype("int8")
    dropped = int((~keep).sum())
    if dropped:
        log.info("Descartados %d artículos posteriores al último cierre de la rejilla", dropped)
    return kept[["article_id", "ts_utc", "ts_close", "segment", "time_known"]]


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description="Alinea news_ndx.parquet a la rejilla RTH")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    cfg = load_config(args.config, args.overrides)
    paths = data_paths(cfg)
    news = pd.read_parquet(paths.news_ndx, columns=["article_id", "ts_utc", "time_known"])
    grid = build_rth_grid(cfg.data.start, cfg.data.end, cfg.data.bar_minutes)
    aligned = align_news(news, grid, cfg.data.bar_minutes)
    aligned.to_parquet(paths.news_aligned, index=False)
    share_in = float((aligned["segment"] == "in").mean())
    log.info("Escrito %s: %d artículos, %.1f%% en horario, %.1f%% con hora conocida",
             paths.news_aligned, len(aligned), 100 * share_in, 100 * aligned["time_known"].mean())
    return aligned


if __name__ == "__main__":
    main()
