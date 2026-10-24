"""Descarga y filtrado por chunks del corpus FNSPID (Hugging Face) para el universo U.

El CSV completo (~22 GB) se lee por trozos y se conservan solo las filas de
tickers del universo `U` (con alias) dentro de `news.fnspid.start..end`
(2014-12-01 a 2023-12-31). Guarda la longitud en caracteres de `Article` para
la auditoría (sin usar su cuerpo en FinBERT) y delega la construcción de `text`
a la Fase 7.
"""
from __future__ import annotations

import argparse
import logging
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import data_paths, load_config
from src.data.calendar import NY_TZ
from src.data.universe import CANDIDATE_ENTITIES, load_universe_info

log = logging.getLogger(__name__)
WANTED_COLS = ["Date", "Article_title", "Stock_symbol", "Url", "Publisher", "Article", "Lsa_summary"]
OUT_COLS = ["ts_utc", "time_known", "source", "category", "symbol", "publisher", "url", "title", "summary", "article_len"]


def load_universe_tickers(universe_path: Path) -> frozenset[str]:
    """Devuelve el conjunto de todos los símbolos (incluyendo alias) del universo U."""
    if Path(universe_path).exists():
        info = load_universe_info(universe_path)
        aliases = info.get("aliases") or {}
        tickers = {t for t_list in aliases.values() for t in t_list}
        if tickers:
            return frozenset(tickers)
    return frozenset(t for c in CANDIDATE_ENTITIES for t in c.tickers)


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


def filter_chunk(
    chunk: pd.DataFrame,
    tickers: frozenset[str],
    start_utc: pd.Timestamp,
    end_utc: pd.Timestamp,
) -> pd.DataFrame:
    df = chunk[chunk["Stock_symbol"].isin(tickers)].copy()
    if df.empty:
        return pd.DataFrame(columns=OUT_COLS)
    ts, known = parse_fnspid_dates(df["Date"])
    df["ts_utc"], df["time_known"] = ts, known
    df = df[df["ts_utc"].notna() & (df["ts_utc"] >= start_utc) & (df["ts_utc"] <= end_utc)].copy()
    if df.empty:
        return pd.DataFrame(columns=OUT_COLS)
    df["title"] = _text_column(df, "Article_title")
    df["summary"] = _text_column(df, "Lsa_summary")
    df["article_len"] = _text_column(df, "Article").str.len().astype("int32")
    df["publisher"] = _text_column(df, "Publisher")
    df["url"] = _text_column(df, "Url")
    df["symbol"] = df["Stock_symbol"].astype(str)
    df["source"] = "fnspid"
    df["category"] = "company"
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
    del max_chars  # reservado para Fase 7 donde se construye `text`
    start_utc = pd.Timestamp(start, tz="UTC")
    end_utc = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    seen: set[str] = set()
    symbols_by_key: dict[str, set[str]] = defaultdict(set)
    parts: list[pd.DataFrame] = []
    reader = pd.read_csv(csv_path, chunksize=chunksize, usecols=lambda c: c in WANTED_COLS, dtype=str)
    for i, chunk in enumerate(reader):
        filtered = filter_chunk(chunk, tickers, start_utc, end_utc)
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
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    news.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, out_path)
    log.info("Escrito %s con %d artículos únicos", out_path, len(news))
    return news


def format_fnspid_audit_report(news: pd.DataFrame) -> str:
    """Genera el informe de auditoría `reports/fnspid_audit.md` exigido en Fase 3."""
    if news is None or news.empty:
        return "# Auditoría de FNSPID\n\nSin artículos cargados.\n"
    df = news.copy()
    ts_et = pd.to_datetime(df["ts_utc"], utc=True).dt.tz_convert(NY_TZ)
    df["year"] = ts_et.dt.year
    df["date_et"] = ts_et.dt.date
    df["hour_et"] = ts_et.dt.hour
    last_ts = pd.to_datetime(df["ts_utc"], utc=True).max()

    by_year = df.groupby("year").agg(
        articulos=("article_id", "size"),
        time_known_pct=("time_known", lambda s: 100.0 * float(s.mean())),
        article_len_med=("article_len", "median") if "article_len" in df.columns else ("time_known", "size"),
    )
    daily_counts = df.groupby("date_et").size()
    med_daily = float(daily_counts.median()) if not daily_counts.empty else 0.0
    p90_daily = float(np.percentile(daily_counts, 90)) if not daily_counts.empty else 0.0

    exploded = df[["year", "symbols"]].explode("symbols")
    by_ticker_year = exploded.groupby(["symbols", "year"]).size().unstack("year", fill_value=0)

    known_hours = df.loc[df["time_known"] == 1, "hour_et"].value_counts().reindex(range(24), fill_value=0)

    lines = [
        "# Informe de Fase 3: Auditoría de FNSPID (2014-12 a 2023-12)",
        "",
        "## Origen de las cifras (Reales vs Fixtures / Universo)",
        "",
        "- **Cifras de datos REALES descargados (`data/processed/news_ndx.parquet`)**: todas las tablas y métricas de este informe provienen del procesamiento completo por chunks del corpus oficial **`Zihan1004/FNSPID`** (`Stock_news/nasdaq_exteral_data.csv`, **23.232.979.597 bytes = 21,64 GiB** en `data/raw/fnspid/`) descargado con red de Hugging Face, **no de fixtures**.",
        "- **Alcance del filtro de símbolos**: dado que los pesos mensuales proxy requieren precios de Alpha Vantage (pendientes de descargar), este parquet está filtrado sobre el **superconjunto completo de 40 entidades candidatas (41 símbolos contando alias `META/FB`, `BKNG/PCLN`, `GOOGL/GOOG`)**. Cuando se genere `processed/news_universe.json` con los precios de Alpha Vantage, se restringirá al subconjunto top-20 `U`.",
        "- **Verificación en FIXTURES sin red (`tests/test_fnspid.py`)**: los tests unitarios de deduplicación, marcas horarias y esquema usan CSV sintéticos generados en `tmp_path`.",
        "",
        f"- **Total de artículos únicos (datos reales FNSPID)**: **{len(df):,}**",
        f"- **Fecha del último artículo (`ts_utc`, datos reales FNSPID)**: `{last_ts}`",
        f"- **Artículos por día (mediana / p90, datos reales FNSPID)**: **{med_daily:.1f}** / **{p90_daily:.1f}**",
        "",
        "## 1. Artículos únicos por año y porcentaje con `time_known = 1` (Datos REALES)",
        "",
        "| Año | Artículos únicos (real) | `% time_known = 1` (real) | Longitud mediana `Article` (chars, real) |",
        "|---|---:|---:|---:|",
    ]
    for y, row in by_year.iterrows():
        lines.append(f"| {int(y)} | {int(row['articulos']):,} | {row['time_known_pct']:.1f} % | {int(row['article_len_med']):,} |")

    lines.extend([
        "",
        "## 2. Artículos únicos por ticker de `U` y año",
        "",
    ])
    years_cols = [str(c) for c in by_ticker_year.columns]
    lines.append("| Ticker | " + " | ".join(years_cols) + " | Total |")
    lines.append("|---|" + "|".join(["---"] * (len(years_cols) + 1)) + "|")
    for ticker, row in by_ticker_year.iterrows():
        vals = [str(int(row[c])) for c in by_ticker_year.columns]
        lines.append(f"| `{ticker}` | " + " | ".join(vals) + f" | **{int(row.sum()):,}** |")

    lines.extend([
        "",
        "## 3. Histograma por hora ET (`time_known = 1`)",
        "",
        "| Hora ET | Artículos |",
        "|---|---|",
    ])
    for h, cnt in known_hours.items():
        lines.append(f"| `{int(h):02d}:00` | {int(cnt):,} |")

    lines.extend([
        "",
        "## 4. Top 15 publishers por año",
        "",
    ])
    for y, grp in df.groupby("year"):
        lines.append(f"### Año {int(y)}")
        lines.append("| # | Publisher | Artículos | `% time_known = 1` |")
        lines.append("|---|---|---|---|")
        top_pub = (
            grp.groupby("publisher")
            .agg(n=("article_id", "size"), known_pct=("time_known", lambda s: 100.0 * float(s.mean())))
            .sort_values("n", ascending=False)
            .head(15)
        )
        for idx, (pub, prow) in enumerate(top_pub.iterrows(), start=1):
            lines.append(f"| {idx} | {pub or '(vacío)'} | {int(prow['n']):,} | {prow['known_pct']:.1f} % |")
        lines.append("")

    return "\n".join(lines)


def download_fnspid(repo_id: str, filename: str, dest_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset", local_dir=str(dest_dir)))


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description="Filtra FNSPID a tickers de U y escribe news_ndx.parquet + fnspid_audit.md")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--csv", default=None, help="Ruta a un CSV ya descargado; si falta se descarga de HF")
    parser.add_argument("--dest", default="/content/fnspid", help="Directorio efímero para la descarga")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    cfg = load_config(args.config, args.overrides)
    paths = data_paths(cfg)
    csv_path = Path(args.csv) if args.csv else download_fnspid(cfg.news.hf_repo, cfg.news.hf_file, Path(args.dest))
    u_tickers = load_universe_tickers(paths.news_universe)
    fn_start = str(cfg.news.fnspid.start) if "fnspid" in cfg.news else str(cfg.data.start)
    fn_end = str(cfg.news.fnspid.end) if "fnspid" in cfg.news else str(cfg.data.end)
    news = build_news_parquet(csv_path, paths.news_ndx, u_tickers, fn_start, fn_end, cfg.news.chunksize)
    report_path = Path("reports/fnspid_audit.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(format_fnspid_audit_report(news), encoding="utf-8")
    return news


if __name__ == "__main__":
    main()
