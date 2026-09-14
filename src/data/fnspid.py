"""Descarga y filtrado por chunks del corpus FNSPID (Hugging Face).

El CSV completo (~22 GB) se lee por trozos y se conservan solo las filas de
tickers del Nasdaq-100 dentro del rango de fechas. Se deduplica por URL y,
si no hay URL, por título + minuto. Los símbolos de las filas duplicadas se
agrupan en la lista `symbols`. Las filas con fecha sin hora (00:00:00) se
marcan `time_known = 0`.

Uso: python -m src.data.fnspid --config configs/colab.yaml
"""
from __future__ import annotations

import argparse
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import data_paths, load_config
from src.data.nasdaq100 import NASDAQ100_TICKERS

log = logging.getLogger(__name__)
WANTED_COLS = ["Date", "Article_title", "Stock_symbol", "Url", "Publisher", "Lsa_summary"]
OUT_COLS = ["ts_utc", "time_known", "symbol", "publisher", "url", "title", "text"]


def parse_fnspid_dates(raw: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Acepta 'YYYY-MM-DD HH:MM:SS UTC' y 'YYYY-MM-DD'. Medianoche exacta => hora desconocida."""
    cleaned = raw.astype(str).str.strip().str.replace(r"\s*UTC$", "", regex=True)
    ts = pd.to_datetime(cleaned, utc=True, errors="coerce", format="mixed")
    midnight = (ts.dt.hour == 0) & (ts.dt.minute == 0) & (ts.dt.second == 0)
    time_known = (ts.notna() & ~midnight).astype("int8")
    return ts, time_known


def _text_column(df: pd.DataFrame, name: str) -> pd.Series:
    if name in df.columns:
        return df[name].fillna("").astype(str).str.strip()
    return pd.Series("", index=df.index, dtype=str)


def filter_chunk(chunk: pd.DataFrame, tickers: frozenset[str], start_utc: pd.Timestamp, end_utc: pd.Timestamp, max_chars: int) -> pd.DataFrame:
    df = chunk[chunk["Stock_symbol"].isin(tickers)].copy()
    if df.empty:
        return pd.DataFrame(columns=OUT_COLS)
    ts, known = parse_fnspid_dates(df["Date"])
    df["ts_utc"], df["time_known"] = ts, known
    df = df[df["ts_utc"].notna() & (df["ts_utc"] >= start_utc) & (df["ts_utc"] <= end_utc)].copy()
    title = _text_column(df, "Article_title")
    summary = _text_column(df, "Lsa_summary")
    df["title"] = title
    df["text"] = (title + ". " + summary).str.slice(0, max_chars)
    df["publisher"] = _text_column(df, "Publisher")
    df["url"] = _text_column(df, "Url")
    df["symbol"] = df["Stock_symbol"].astype(str)
    return df[OUT_COLS].reset_index(drop=True)


def dedup_key(df: pd.DataFrame) -> pd.Series:
    """URL si existe; si no, título + timestamp al minuto."""
    alt = df["title"] + "|" + df["ts_utc"].dt.floor("min").astype(str)
    return df["url"].where(df["url"].str.len() > 0, alt)


def build_news_parquet(
    csv_path: Path,
    out_path: Path,
    tickers: frozenset[str],
    start: str,
    end: str,
    chunksize: int = 200_000,
    max_chars: int = 1000,
) -> pd.DataFrame:
    start_utc = pd.Timestamp(start, tz="UTC")
    end_utc = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    seen: set[str] = set()
    symbols_by_key: dict[str, set[str]] = defaultdict(set)
    parts: list[pd.DataFrame] = []
    reader = pd.read_csv(csv_path, chunksize=chunksize, usecols=lambda c: c in WANTED_COLS, dtype=str)
    for i, chunk in enumerate(reader):
        filtered = filter_chunk(chunk, tickers, start_utc, end_utc, max_chars)
        if filtered.empty:
            continue
        keys = dedup_key(filtered)
        for key, symbol in zip(keys, filtered["symbol"]):
            symbols_by_key[key].add(symbol)
        already = keys.map(seen.__contains__).to_numpy(dtype=bool)
        is_new = ~already & ~keys.duplicated(keep="first").to_numpy()
        new_rows = filtered[is_new].copy()
        new_rows["dedup_key"] = keys[is_new].to_numpy()
        seen.update(new_rows["dedup_key"].tolist())
        parts.append(new_rows.drop(columns=["symbol"]))
        log.info("Chunk %d: %d filas conservadas, %d únicas acumuladas", i, len(filtered), len(seen))
    if not parts:
        raise ValueError("Ningún artículo pasó el filtro de tickers y fechas")
    news = pd.concat(parts, ignore_index=True)
    news["symbols"] = news["dedup_key"].map(lambda k: sorted(symbols_by_key[k]))
    news = news.drop(columns=["dedup_key"]).sort_values("ts_utc", kind="stable").reset_index(drop=True)
    news.insert(0, "article_id", np.arange(len(news), dtype="int64"))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    news.to_parquet(out_path, index=False)
    log.info("Escrito %s con %d artículos únicos", out_path, len(news))
    return news


def download_fnspid(repo_id: str, filename: str, dest_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset", local_dir=str(dest_dir)))


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description="Filtra FNSPID a tickers del NDX y escribe news_ndx.parquet")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--csv", default=None, help="Ruta a un CSV ya descargado; si falta se descarga de HF")
    parser.add_argument("--dest", default="/content/fnspid", help="Directorio efímero para la descarga")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    cfg = load_config(args.config, args.overrides)
    paths = data_paths(cfg)
    csv_path = Path(args.csv) if args.csv else download_fnspid(cfg.news.hf_repo, cfg.news.hf_file, Path(args.dest))
    return build_news_parquet(csv_path, paths.news_ndx, NASDAQ100_TICKERS, cfg.data.start, cfg.data.end, cfg.news.chunksize, cfg.news.max_chars)


if __name__ == "__main__":
    main()
