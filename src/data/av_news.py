"""Descarga y normalización de Alpha Vantage NEWS_SENTIMENT (Sección 6 de la spec).

Incluye:
- Sonda `--probe` para verificar la fecha de inicio de cobertura en `reports/av_news_probe.md`.
- Descarga mensual por ticker de `U` (con alias) y por topic de `news.av.topics` con
  partición recursiva de ventanas cuando `len(feed) == 1000`.
- Normalización y deduplicación por URL hacia `processed/news_av.parquet`.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import requests

from src.config import data_paths, load_config
from src.data.alphavantage import BASE_URL, classify_response, load_api_key
from src.data.fnspid import load_universe_tickers

log = logging.getLogger(__name__)


def _atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_to_parquet(df: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def parse_av_timestamp(raw: pd.Series) -> pd.Series:
    """Convierte `YYYYMMDDTHHMMSS` o `YYYYMMDDTHHMM` a Timestamp UTC."""
    s = raw.astype(str).str.strip()
    s = s.where(s.str.len() != 13, s + "00")
    return pd.to_datetime(s, format="%Y%m%dT%H%M%S", utc=True, errors="coerce")


def make_av_news_fetch(
    api_key: str,
    timeout: int = 60,
    max_retries: int = 4,
    retry_backoff_s: float = 15.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Callable[[dict], dict]:
    session = requests.Session()

    def fetch_params(extra_params: dict) -> dict:
        params = {
            "function": "NEWS_SENTIMENT",
            "apikey": api_key,
            **extra_params,
        }
        attempt = 0
        while True:
            resp = session.get(BASE_URL, params=params, timeout=timeout)
            resp.raise_for_status()
            text = resp.text
            kind = classify_response(text)
            if kind == "rate_limit" and attempt < max_retries:
                wait = retry_backoff_s * (2 ** attempt)
                log.warning("Rate limit en NEWS_SENTIMENT; reintento %d/%d tras %.1f s", attempt + 1, max_retries, wait)
                sleep_fn(wait)
                attempt += 1
                continue
            if kind in ("rate_limit", "premium_endpoint"):
                raise RuntimeError(f"NEWS_SENTIMENT detenido por {kind}: {text[:200]}")
            data = json.loads(text)
            if "Error Message" in data:
                raise RuntimeError(f"Error de API en NEWS_SENTIMENT: {data['Error Message']}")
            return data

    return fetch_params


def run_probe(fetch_fn: Callable[[dict], dict], report_path: Path) -> dict:
    """Ejecuta la sonda inicial sobre AAPL y economy_monetary desde 2015-01-01."""
    res_aapl = fetch_fn({"tickers": "AAPL", "time_from": "20150101T0000", "sort": "EARLIEST", "limit": "50"})
    res_macro = fetch_fn({"topics": "economy_monetary", "time_from": "20150101T0000", "sort": "EARLIEST", "limit": "50"})

    def _earliest(payload: dict) -> pd.Timestamp | None:
        feed = payload.get("feed") or []
        if not feed:
            return None
        ts = parse_av_timestamp(pd.Series([item.get("time_published", "") for item in feed])).dropna()
        return ts.min() if not ts.empty else None

    t_aapl = _earliest(res_aapl)
    t_macro = _earliest(res_macro)
    cutoff = pd.Timestamp("2022-03-01 00:00:00+00:00")
    before_cutoff = any(t is not None and t < cutoff for t in (t_aapl, t_macro))

    lines = [
        "# Sonda de Cobertura Alpha Vantage `NEWS_SENTIMENT`",
        "",
        f"- **`tickers=AAPL` (`sort=EARLIEST`, `time_from=20150101T0000`)**: `{t_aapl}`",
        f"- **`topics=economy_monetary` (`sort=EARLIEST`, `time_from=20150101T0000`)**: `{t_macro}`",
        f"- **¿Empieza antes de `2022-03-01`?**: `{'SÍ (REVISAR D4)' if before_cutoff else 'No (coherente con D4)'}`",
        "",
    ]
    _atomic_write_text(report_path, "\n".join(lines))
    if before_cutoff:
        raise RuntimeError(
            f"ALERTA: La cobertura de Alpha Vantage NEWS_SENTIMENT empieza antes de 2022-03 "
            f"(AAPL={t_aapl}, economy_monetary={t_macro}). Deteniendo ejecución según Sección 6 (cambia D4)."
        )
    return {
        "aapl_earliest": str(t_aapl) if t_aapl is not None else None,
        "macro_earliest": str(t_macro) if t_macro is not None else None,
    }


def _fmt_window_bounds(dt_from: pd.Timestamp, dt_to: pd.Timestamp) -> tuple[str, str]:
    return dt_from.strftime("%Y%m%d") + "T0000", dt_to.strftime("%Y%m%d") + "T2359"


def download_window_recursive(
    out_dir: Path,
    target_kind: str,
    target_name: str,
    dt_from: pd.Timestamp,
    dt_to: pd.Timestamp,
    fetch_json: Callable[[str, str, str, str], dict],
    sleep_s: float = 0.85,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> int:
    """Descarga una ventana `[dt_from, dt_to]` y la parte por la mitad si devuelve 1000 artículos."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_from, t_to = _fmt_window_bounds(dt_from, dt_to)
    target_file = out_dir / f"{t_from}_{t_to}.json"
    if target_file.exists():
        return 0

    days = (dt_to.normalize() - dt_from.normalize()).days
    # Si ya existen subventanas en disco para este tramo, descendemos directamente sin pedir el padre
    if days >= 1 and any(out_dir.glob(f"{t_from}_*.json")):
        mid = dt_from.normalize() + pd.Timedelta(days=days // 2)
        c1 = download_window_recursive(out_dir, target_kind, target_name, dt_from.normalize(), mid, fetch_json, sleep_s, sleep_fn)
        c2 = download_window_recursive(out_dir, target_kind, target_name, mid + pd.Timedelta(days=1), dt_to.normalize(), fetch_json, sleep_s, sleep_fn)
        return c1 + c2

    payload = fetch_json(target_kind, target_name, t_from, t_to)
    calls = 1
    if sleep_s > 0:
        sleep_fn(sleep_s)

    feed = payload.get("feed") or []
    if len(feed) >= 1000 and days >= 1:
        mid = dt_from.normalize() + pd.Timedelta(days=days // 2)
        log.info("Ventana %s [%s..%s] devolvió >=1000 artículos; partiendo en %s", target_name, t_from, t_to, mid.strftime("%Y-%m-%d"))
        c1 = download_window_recursive(out_dir, target_kind, target_name, dt_from.normalize(), mid, fetch_json, sleep_s, sleep_fn)
        c2 = download_window_recursive(out_dir, target_kind, target_name, mid + pd.Timedelta(days=1), dt_to.normalize(), fetch_json, sleep_s, sleep_fn)
        return calls + c1 + c2

    _atomic_write_text(target_file, json.dumps(payload))
    return calls


def normalize_av_news(
    raw_av_news_dir: Path,
    out_path: Path,
    universe_tickers: frozenset[str],
    relevance_min: float = 0.25,
) -> pd.DataFrame:
    """Lee todos los crudos de `raw/av_news/`, deduplica por URL y escribe `processed/news_av.parquet`."""
    raw_av_news_dir = Path(raw_av_news_dir)
    files = sorted(raw_av_news_dir.rglob("*.json"))
    seen_keys: set[str] = set()
    rows: list[dict] = []

    for f in files:
        try:
            payload = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        for item in payload.get("feed") or []:
            url = str(item.get("url") or "").strip()
            title = str(item.get("title") or "").strip()
            t_pub = str(item.get("time_published") or "").strip()
            dedup = url if url else f"{title}|{t_pub}"
            if not dedup or dedup in seen_keys:
                continue
            seen_keys.add(dedup)

            ts_sent = item.get("ticker_sentiment") or []
            matched_syms: list[str] = []
            for ts_entry in ts_sent:
                tk = str(ts_entry.get("ticker") or "").strip()
                try:
                    rel = float(ts_entry.get("relevance_score", 0.0))
                except (TypeError, ValueError):
                    rel = 0.0
                if tk in universe_tickers and rel >= relevance_min and tk not in matched_syms:
                    matched_syms.append(tk)
            matched_syms.sort()

            try:
                overall_score = float(item.get("overall_sentiment_score", 0.0))
            except (TypeError, ValueError):
                overall_score = 0.0

            rows.append({
                "time_published": t_pub,
                "title": title,
                "summary": str(item.get("summary") or "").strip(),
                "publisher": str(item.get("source") or "").strip(),
                "source": "av",
                "source_domain": str(item.get("source_domain") or "").strip(),
                "url": url,
                "topics": json.dumps(item.get("topics") or []),
                "ticker_sentiment": json.dumps(ts_sent),
                "overall_sentiment_score": overall_score,
                "symbols": matched_syms,
                "category": "company" if matched_syms else "macro_av",
                "time_known": np.int8(1),
            })

    cols = [
        "article_id", "ts_utc", "time_known", "category", "source", "publisher",
        "source_domain", "symbols", "title", "summary", "url",
        "topics", "ticker_sentiment", "overall_sentiment_score",
    ]
    if not rows:
        empty = pd.DataFrame(columns=cols)
        _atomic_to_parquet(empty, out_path)
        return empty

    df = pd.DataFrame(rows)
    df["ts_utc"] = parse_av_timestamp(df["time_published"])
    df = df[df["ts_utc"].notna()].drop(columns=["time_published"]).sort_values("ts_utc", kind="stable").reset_index(drop=True)
    df.insert(0, "article_id", np.arange(len(df), dtype="int64"))
    df = df[cols]
    _atomic_to_parquet(df, out_path)
    return df


def format_av_news_report(df: pd.DataFrame, n_calls: int, top10_entities: list[str] | None = None) -> str:
    lines = [
        "# Informe de Fase 4: Alpha Vantage `NEWS_SENTIMENT`",
        "",
        f"- **Llamadas API empleadas en esta ejecución**: **{n_calls}**",
        f"- **Artículos únicos normalizados (`processed/news_av.parquet`)**: **{len(df):,}**",
        f"  - `category = company`: **{int((df['category'] == 'company').sum()) if not df.empty else 0:,}**",
        f"  - `category = macro_av` (solo ablación): **{int((df['category'] == 'macro_av').sum()) if not df.empty else 0:,}**",
        "",
    ]
    if df is not None and not df.empty:
        tmp = df[df["category"] == "company"].copy()
        tmp["month"] = pd.to_datetime(tmp["ts_utc"], utc=True).dt.strftime("%Y-%m")
        exploded = tmp[["month", "symbols"]].explode("symbols")
        pivot = exploded.groupby(["symbols", "month"]).size().unstack("month", fill_value=0)
        lines.append("## Artículos por ticker y mes")
        lines.append("")
        if not pivot.empty:
            months = [str(c) for c in pivot.columns]
            lines.append("| Ticker | Total |")
            lines.append("|---|---|")
            for tk, row in pivot.iterrows():
                lines.append(f"| `{tk}` | {int(row.sum()):,} |")
            lines.append("")

        if top10_entities:
            months_24_25 = [p.strftime("%Y-%m") for p in pd.period_range("2024-01", "2025-12", freq="M")]
            missing_pairs: list[str] = []
            for tk in top10_entities:
                for m in months_24_25:
                    cnt = int(pivot.loc[tk, m]) if (tk in pivot.index and m in pivot.columns) else 0
                    if cnt == 0:
                        missing_pairs.append(f"{tk}:{m}")
            lines.append(f"- **Meses de 2024–2025 sin artículos para algún top 10**: `{missing_pairs or 'ninguno'}`")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description="Descarga y normaliza Alpha Vantage NEWS_SENTIMENT")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--probe", action="store_true", help="Ejecuta solo la sonda de cobertura inicial")
    parser.add_argument("--normalize-only", action="store_true", help="Solo normaliza los JSON crudos ya descargados")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config, args.overrides)
    paths = data_paths(cfg)
    u_tickers = load_universe_tickers(paths.news_universe)

    n_calls = 0
    if not args.normalize_only:
        api_key = load_api_key()
        fetch_fn = make_av_news_fetch(api_key)
        if args.probe:
            run_probe(fetch_fn, Path("reports/av_news_probe.md"))
            return pd.DataFrame()

        sleep_s = max(60.0 / float(cfg.news.av.requests_per_min), 0.85)

        def fetch_window(kind: str, name: str, t_from: str, t_to: str) -> dict:
            return fetch_fn({kind: name, "time_from": t_from, "time_to": t_to, "sort": "EARLIEST", "limit": "1000"})

        periods = pd.period_range(cfg.news.av.start, cfg.news.av.end, freq="M")
        for tk in sorted(u_tickers):
            for per in periods:
                n_calls += download_window_recursive(
                    paths.raw_av_news_dir / tk,
                    "tickers",
                    tk,
                    per.start_time.normalize(),
                    per.end_time.normalize(),
                    fetch_window,
                    sleep_s=sleep_s,
                )
        for topic in cfg.news.av.topics:
            for per in periods:
                n_calls += download_window_recursive(
                    paths.raw_av_news_dir / f"topic_{topic}",
                    "topics",
                    str(topic),
                    per.start_time.normalize(),
                    per.end_time.normalize(),
                    fetch_window,
                    sleep_s=sleep_s,
                )

    df = normalize_av_news(
        paths.raw_av_news_dir,
        paths.news_av,
        u_tickers,
        relevance_min=float(cfg.news.av.relevance_min),
    )
    report_path = Path("reports/av_news.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(format_av_news_report(df, n_calls=n_calls), encoding="utf-8")
    return df


if __name__ == "__main__":
    main()

