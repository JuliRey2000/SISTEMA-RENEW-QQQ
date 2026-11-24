"""Descarga y filtrado del archivo histórico de The New York Times (Sección 7 de la spec).

Endpoint: `/svc/archive/v1/{year}/{month}.json` (2014-12 a 2025-12).
Guarda el crudo mensual en `raw/nyt/YYYY-MM.json` de forma idempotente y
filtra noticias macroeconómicas hacia `processed/news_macro.parquet`.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import os
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import requests

from src.config import data_paths, load_config
from src.data.alphavantage import month_range
from src.data.calendar import NY_TZ

from src.data.alphavantage import redact_secret

log = logging.getLogger(__name__)
NYT_ARCHIVE_URL = "https://api.nytimes.com/svc/archive/v1/{year}/{month}.json"
CORE_BUSINESS_DESKS = frozenset({"Business", "BusinessDay", "Business Day", "Financial", "Economy", "DealBook"})


# Tipos de material que no son noticia económica aunque salgan de las secciones admitidas.
EXCLUDED_MATERIAL = ("obituary", "death notice", "crossword", "correction", "video", "interactive", "slideshow", "audio")


def load_nyt_api_key() -> str:
    from src.config import load_secret

    key = load_secret("NYT_API_KEY")
    if not key:
        raise RuntimeError("Falta NYT_API_KEY válida en el entorno, en .env o en los Secretos de Colab")
    return key


def keyword_pattern(macro_keywords: list[str]) -> re.Pattern:
    """Palabras clave como términos completos: `fed` no debe aceptar "federal", "confederate" ni "briefed"."""
    alternatives = "|".join(re.escape(k.lower()) for k in macro_keywords if k)
    return re.compile(rf"\b(?:{alternatives})\b") if alternatives else re.compile(r"(?!x)x")


def _atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def download_nyt_range(
    start: str,
    end: str,
    out_dir: Path,
    api_key: str,
    sleep_s: float = 12.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    max_retries: int = 4,
) -> list[str]:
    """Descarga cada mes faltante de NYT Archive API respetando códigos 429."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    months = month_range(start, end)
    completed: list[str] = []
    for i, ym in enumerate(months):
        target = out_dir / f"{ym}.json"
        if target.exists():
            continue
        year_s, month_s = ym.split("-")
        url = NYT_ARCHIVE_URL.format(year=int(year_s), month=int(month_s))
        attempt = 0
        while True:
            resp = session.get(url, params={"api-key": api_key}, timeout=90)
            if resp.status_code == 429 and attempt < max_retries:
                wait = 15.0 * (2 ** attempt)
                log.warning("NYT 429 en %s; reintento %d/%d tras %.1f s", ym, attempt + 1, max_retries, wait)
                sleep_fn(wait)
                attempt += 1
                continue
            if resp.status_code != 200:
                # raise_for_status incluiría la URL con `api-key=` en el mensaje
                raise RuntimeError(f"NYT Archive devolvió HTTP {resp.status_code} para {ym}: {redact_secret(resp.text[:200], api_key)}")
            try:
                docs = (json.loads(resp.text).get("response") or {}).get("docs")
            except (json.JSONDecodeError, AttributeError):
                docs = None
            if not isinstance(docs, list):
                # Un cuerpo ilegible guardado como mes hecho no se volvería a pedir nunca
                raise RuntimeError(f"NYT Archive devolvió un cuerpo sin `response.docs` para {ym}; no se guarda")
            _atomic_write_text(target, resp.text)
            completed.append(ym)
            break
        if sleep_s > 0 and i < len(months) - 1:
            sleep_fn(sleep_s)
    return completed


def filter_nyt_docs(
    docs: list[dict],
    allowed_desks: set[str],
    macro_keywords: list[str],
    intraday_time: bool = False,
) -> pd.DataFrame:
    """Filtra documentos de un mes de NYT Archive según desks y palabras clave macro.

    Con `intraday_time=False` (por defecto) todo artículo sale con `time_known = 0`: la
    Archive API devuelve `pub_date` de la primera publicación pero el titular de la última
    versión, así que un titular puede describir un hecho posterior a su `pub_date`
    ("Fed Raises Interest Rates..." con `pub_date` 05:00 ET del día de la decisión). Con
    la regla D7 el artículo entra en la primera vela de la sesión siguiente. Medido sobre
    el corpus real: con la hora intradía, el signo de los titulares de mercado predice el
    retorno hasta el cierre de la misma sesión (t = 5,5); sin ella, no (t = -0,1).
    """
    cols = ["ts_utc", "time_known", "source", "category", "title", "summary", "url", "news_desk", "section_name"]
    if not docs:
        return pd.DataFrame(columns=cols)

    kw_re = keyword_pattern(macro_keywords)
    rows: list[dict] = []
    for doc in docs:
        if not isinstance(doc, dict):
            continue
        desk = str(doc.get("news_desk") or "").strip()
        section = str(doc.get("section_name") or "").strip()
        if desk not in allowed_desks and section not in allowed_desks:
            continue
        material = f"{doc.get('type_of_material') or ''} {doc.get('document_type') or ''}".lower()
        if any(kind in material for kind in EXCLUDED_MATERIAL):
            continue

        headline = doc.get("headline")
        title = str(headline.get("main") if isinstance(headline, dict) else (headline or "")).strip()
        summary = str(doc.get("abstract") or doc.get("snippet") or "").strip()
        if not title:
            continue

        is_core_business = (desk in CORE_BUSINESS_DESKS) or (section in CORE_BUSINESS_DESKS)
        if not is_core_business:
            combined = f"{title} {summary}".lower()
            if not kw_re.search(combined):
                continue

        rows.append({
            "pub_date": str(doc.get("pub_date") or "").strip(),
            "title": title,
            "summary": summary,
            "url": str(doc.get("web_url") or "").strip(),
            "news_desk": desk,
            "section_name": section,
            "source": "nyt",
            "category": "macro",
        })

    if not rows:
        return pd.DataFrame(columns=cols)

    df = pd.DataFrame(rows)
    df["ts_utc"] = pd.to_datetime(df["pub_date"], utc=True, errors="coerce", format="mixed")
    df = df[df["ts_utc"].notna()].drop(columns=["pub_date"]).reset_index(drop=True)
    if df.empty:
        return pd.DataFrame(columns=cols)

    ts_et = df["ts_utc"].dt.tz_convert(NY_TZ)
    midnight_et = (ts_et.dt.hour == 0) & (ts_et.dt.minute == 0) & (ts_et.dt.second == 0)
    midnight_utc = (df["ts_utc"].dt.hour == 0) & (df["ts_utc"].dt.minute == 0) & (df["ts_utc"].dt.second == 0)

    # Detección de hora por defecto repetida de forma anómala dentro del lote/mes
    hms = ts_et.dt.strftime("%H:%M:%S")
    counts = hms.value_counts()
    anomalous_hms = set(counts[(counts >= 5) & (counts / len(df) > 0.10)].index)
    is_anomalous = hms.isin(anomalous_hms) if len(df) >= 20 else pd.Series(False, index=df.index)

    if intraday_time:
        df["time_known"] = (~(midnight_et | midnight_utc | is_anomalous)).astype("int8")
    else:
        df["time_known"] = np.int8(0)
    df = df.drop_duplicates(subset=["url"], keep="first").sort_values("ts_utc", kind="stable").reset_index(drop=True)
    return df[cols]


def normalize_nyt_dir(
    raw_nyt_dir: Path,
    allowed_desks: set[str],
    macro_keywords: list[str],
    intraday_time: bool = False,
) -> pd.DataFrame:
    """Lee todos los `raw/nyt/YYYY-MM.json`, filtra y deduplica por URL."""
    raw_nyt_dir = Path(raw_nyt_dir)
    files = sorted(raw_nyt_dir.glob("*.json"))
    parts: list[pd.DataFrame] = []
    for f in files:
        try:
            payload = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            log.error("Mes de NYT ilegible, se omite (bórralo y vuelve a descargar): %s", f)
            continue
        docs = ((payload.get("response") or {}).get("docs")) or []
        sub = filter_nyt_docs(docs, allowed_desks, macro_keywords, intraday_time=intraday_time)
        if not sub.empty:
            parts.append(sub)
    if not parts:
        return pd.DataFrame(columns=["ts_utc", "time_known", "source", "category", "title", "summary", "url", "news_desk", "section_name"])
    out = pd.concat(parts, ignore_index=True)
    out = out.drop_duplicates(subset=["url"], keep="first").sort_values("ts_utc", kind="stable").reset_index(drop=True)
    return out


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description="Descarga y filtra NYT Archive API")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--normalize-only", action="store_true", help="Solo filtra los JSON ya descargados")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config, args.overrides)
    paths = data_paths(cfg)

    if not args.normalize_only:
        api_key = load_nyt_api_key()
        download_nyt_range(cfg.news.nyt.start, cfg.news.nyt.end, paths.raw_nyt_dir, api_key)

    nyt_df = normalize_nyt_dir(
        paths.raw_nyt_dir,
        allowed_desks=set(cfg.news.nyt.news_desks),
        macro_keywords=list(cfg.news.nyt.macro_keywords),
        intraday_time=bool(cfg.news.nyt.get("intraday_time", False)),
    )
    from src.data.fomc import build_fomc_dataframe, format_macro_news_report, get_fomc_schedule

    sched = get_fomc_schedule(cfg.news.nyt.start, cfg.news.nyt.end)
    fomc_df = build_fomc_dataframe(sched, paths.raw_fomc_dir)
    report_path = Path("reports/macro_news.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(format_macro_news_report(nyt_df, fomc_df), encoding="utf-8")
    return nyt_df


if __name__ == "__main__":
    main()

