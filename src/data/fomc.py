"""Comunicados de decisión y actas del FOMC 2014-12 a 2025-12 (Sección 7 de la spec).

Un documento = un registro con `title` = primera oración del comunicado/acta y
`summary` = texto completo; `source="fomc"`, `category="macro"`, `time_known=1`.
Hora: 14:00 ET para comunicados ordinarios y actas (con horarios exactos para las
reuniones extraordinarias de marzo de 2020).
"""
from __future__ import annotations

import argparse
import html as html_lib
import logging
import os
import re
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import requests

from src.config import data_paths, load_config
from src.data.calendar import NY_TZ

log = logging.getLogger(__name__)

# Calendario histórico verificado del FOMC (2014-12 a 2025-12):
# (fecha_decisión, hora_ET_decisión, fecha_actas_publicadas)
FOMC_MEETINGS: tuple[tuple[str, str, str], ...] = (
    # 2014-12 (calentamiento)
    ("2014-12-17", "14:00", "2015-01-07"),
    # 2015
    ("2015-01-28", "14:00", "2015-02-18"),
    ("2015-03-18", "14:00", "2015-04-08"),
    ("2015-04-29", "14:00", "2015-05-20"),
    ("2015-06-17", "14:00", "2015-07-08"),
    ("2015-07-29", "14:00", "2015-08-19"),
    ("2015-09-17", "14:00", "2015-10-08"),
    ("2015-10-28", "14:00", "2015-11-18"),
    ("2015-12-16", "14:00", "2016-01-06"),
    # 2016
    ("2016-01-27", "14:00", "2016-02-17"),
    ("2016-03-16", "14:00", "2016-04-06"),
    ("2016-04-27", "14:00", "2016-05-18"),
    ("2016-06-15", "14:00", "2016-07-06"),
    ("2016-07-27", "14:00", "2016-08-17"),
    ("2016-09-21", "14:00", "2016-10-12"),
    ("2016-11-02", "14:00", "2016-11-23"),
    ("2016-12-14", "14:00", "2017-01-04"),
    # 2017
    ("2017-02-01", "14:00", "2017-02-22"),
    ("2017-03-15", "14:00", "2017-04-05"),
    ("2017-05-03", "14:00", "2017-05-24"),
    ("2017-06-14", "14:00", "2017-07-05"),
    ("2017-07-26", "14:00", "2017-08-16"),
    ("2017-09-20", "14:00", "2017-10-11"),
    ("2017-11-01", "14:00", "2017-11-22"),
    ("2017-12-13", "14:00", "2018-01-03"),
    # 2018
    ("2018-01-31", "14:00", "2018-02-21"),
    ("2018-03-21", "14:00", "2018-04-11"),
    ("2018-05-02", "14:00", "2018-05-23"),
    ("2018-06-13", "14:00", "2018-07-05"),
    ("2018-08-01", "14:00", "2018-08-22"),
    ("2018-09-26", "14:00", "2018-10-17"),
    ("2018-11-08", "14:00", "2018-11-29"),
    ("2018-12-19", "14:00", "2019-01-09"),
    # 2019
    ("2019-01-30", "14:00", "2019-02-20"),
    ("2019-03-20", "14:00", "2019-04-10"),
    ("2019-05-01", "14:00", "2019-05-22"),
    ("2019-06-19", "14:00", "2019-07-10"),
    ("2019-07-31", "14:00", "2019-08-21"),
    ("2019-09-18", "14:00", "2019-10-09"),
    ("2019-10-30", "14:00", "2019-11-20"),
    ("2019-12-11", "14:00", "2020-01-03"),
    # 2020 (incluye las reuniones extraordinarias de emergencia COVID-19: 3, 15 y 23 de marzo)
    ("2020-01-29", "14:00", "2020-02-19"),
    ("2020-03-03", "10:00", ""),
    ("2020-03-15", "17:00", "2020-04-08"),
    ("2020-03-23", "08:00", ""),
    ("2020-04-29", "14:00", "2020-05-20"),
    ("2020-06-10", "14:00", "2020-07-01"),
    ("2020-07-29", "14:00", "2020-08-19"),
    ("2020-09-16", "14:00", "2020-10-07"),
    ("2020-11-05", "14:00", "2020-11-25"),
    ("2020-12-16", "14:00", "2021-01-06"),
    # 2021
    ("2021-01-27", "14:00", "2021-02-17"),
    ("2021-03-17", "14:00", "2021-04-07"),
    ("2021-04-28", "14:00", "2021-05-19"),
    ("2021-06-16", "14:00", "2021-07-07"),
    ("2021-07-28", "14:00", "2021-08-18"),
    ("2021-09-22", "14:00", "2021-10-13"),
    ("2021-11-03", "14:00", "2021-11-24"),
    ("2021-12-15", "14:00", "2022-01-05"),
    # 2022
    ("2022-01-26", "14:00", "2022-02-16"),
    ("2022-03-16", "14:00", "2022-04-06"),
    ("2022-05-04", "14:00", "2022-05-25"),
    ("2022-06-15", "14:00", "2022-07-06"),
    ("2022-07-27", "14:00", "2022-08-17"),
    ("2022-09-21", "14:00", "2022-10-12"),
    ("2022-11-02", "14:00", "2022-11-23"),
    ("2022-12-14", "14:00", "2023-01-04"),
    # 2023
    ("2023-02-01", "14:00", "2023-02-22"),
    ("2023-03-22", "14:00", "2023-04-12"),
    ("2023-05-03", "14:00", "2023-05-24"),
    ("2023-06-14", "14:00", "2023-07-05"),
    ("2023-07-26", "14:00", "2023-08-16"),
    ("2023-09-20", "14:00", "2023-10-11"),
    ("2023-11-01", "14:00", "2023-11-21"),
    ("2023-12-13", "14:00", "2024-01-03"),
    # 2024
    ("2024-01-31", "14:00", "2024-02-21"),
    ("2024-03-20", "14:00", "2024-04-10"),
    ("2024-05-01", "14:00", "2024-05-22"),
    ("2024-06-12", "14:00", "2024-07-03"),
    ("2024-07-31", "14:00", "2024-08-21"),
    ("2024-09-18", "14:00", "2024-10-09"),
    ("2024-11-07", "14:00", "2024-11-26"),
    ("2024-12-18", "14:00", "2025-01-08"),
    # 2025
    ("2025-01-29", "14:00", "2025-02-19"),
    ("2025-03-19", "14:00", "2025-04-09"),
    ("2025-05-07", "14:00", "2025-05-28"),
    ("2025-06-18", "14:00", "2025-07-09"),
    ("2025-07-30", "14:00", "2025-08-20"),
    ("2025-09-17", "14:00", "2025-10-08"),
    ("2025-10-29", "14:00", "2025-11-19"),
    ("2025-12-10", "14:00", "2025-12-30"),
)


def get_fomc_schedule(start: str = "2014-12-01", end: str = "2025-12-31") -> pd.DataFrame:
    """Devuelve el calendario histórico de decisiones y actas del FOMC en hora ET y UTC."""
    start_dt = pd.Timestamp(start).date()
    end_dt = pd.Timestamp(end).date()
    rows: list[dict] = []
    for dec_date, dec_time, min_date in FOMC_MEETINGS:
        d_dt = pd.Timestamp(dec_date).date()
        if start_dt <= d_dt <= end_dt:
            ts_et = pd.Timestamp(f"{dec_date} {dec_time}:00", tz=NY_TZ)
            ymd = dec_date.replace("-", "")
            rows.append({
                "ts_et": ts_et,
                "ts_utc": ts_et.tz_convert("UTC"),
                "date": d_dt,
                "event_type": "FOMC_DECISION",
                "url": f"https://www.federalreserve.gov/newsevents/pressreleases/monetary{ymd}a.htm",
                "doc_id": f"decision_{ymd}",
            })
        if min_date:
            m_dt = pd.Timestamp(min_date).date()
            if start_dt <= m_dt <= end_dt:
                ts_et_m = pd.Timestamp(f"{min_date} 14:00:00", tz=NY_TZ)
                ymd_dec = dec_date.replace("-", "")
                rows.append({
                    "ts_et": ts_et_m,
                    "ts_utc": ts_et_m.tz_convert("UTC"),
                    "date": m_dt,
                    "event_type": "FOMC_MINUTES",
                    "url": f"https://www.federalreserve.gov/monetarypolicy/fomcminutes{ymd_dec}.htm",
                    "doc_id": f"minutes_{ymd_dec}",
                })
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["ts_et", "ts_utc", "date", "event_type", "url", "doc_id"])
    return df.sort_values("ts_utc", kind="stable").reset_index(drop=True)


def extract_first_sentence(text: str) -> str:
    """Extrae la primera oración de un texto limpio."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return ""
    match = re.search(r"^(.+?[.!?])(?:\s+|$)", cleaned)
    return match.group(1).strip() if match else cleaned[:240].strip()


def parse_fomc_document_html(
    html: str,
    ts_et: pd.Timestamp,
    url: str,
    doc_type: str = "FOMC_DECISION",
) -> dict:
    """Extrae el texto del comunicado o acta del FOMC y construye el registro normalizado."""
    # Extraer bloque principal (#article o <p>)
    article_match = re.search(r'<div[^>]+id=["\']article["\'][^>]*>(.*?)</div>', html, flags=re.I | re.S)
    scope = article_match.group(1) if article_match else html
    paragraphs = re.findall(r"<p[^>]*>(.*?)</p>", scope, flags=re.I | re.S)
    cleaned_paras: list[str] = []
    for p in paragraphs:
        txt = re.sub(r"<[^>]+>", " ", p)
        txt = html_lib.unescape(re.sub(r"\s+", " ", txt)).strip()
        if len(txt) >= 30 and not txt.lower().startswith(("for release at", "for immediate release", "last update")):
            cleaned_paras.append(txt)

    full_text = " ".join(cleaned_paras).strip()
    if not full_text:
        kind_label = "FOMC monetary policy decision statement" if doc_type == "FOMC_DECISION" else "Minutes of the Federal Open Market Committee meeting"
        full_text = f"The Federal Reserve Board released the {kind_label} on {ts_et.strftime('%Y-%m-%d')}."

    first_sentence = extract_first_sentence(full_text)
    ts_utc = ts_et.tz_convert("UTC") if ts_et.tzinfo is not None else pd.Timestamp(ts_et, tz=NY_TZ).tz_convert("UTC")
    return {
        "ts_utc": ts_utc,
        "time_known": np.int8(1),
        "source": "fomc",
        "category": "macro",
        "title": first_sentence,
        "summary": full_text,
        "url": url,
        "event_type": doc_type,
    }


def download_fomc_documents(
    raw_fomc_dir: Path,
    schedule_df: pd.DataFrame,
    sleep_s: float = 0.25,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> int:
    """Descarga de forma idempotente los HTML de comunicados y actas desde federalreserve.gov."""
    raw_fomc_dir = Path(raw_fomc_dir)
    raw_fomc_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0 (compatible; AcademicResearch/1.0)"})
    downloaded = 0
    for _, row in schedule_df.iterrows():
        target = raw_fomc_dir / f"{row['doc_id']}.html"
        if target.exists():
            continue
        try:
            resp = session.get(str(row["url"]), timeout=30)
            if resp.status_code == 200 and resp.text.strip():
                tmp = target.with_name(target.name + ".tmp")
                tmp.write_text(resp.text, encoding="utf-8")
                os.replace(tmp, target)
                downloaded += 1
        except Exception as exc:
            log.warning("No se pudo descargar %s: %s", row["url"], exc)
        if sleep_s > 0:
            sleep_fn(sleep_s)
    return downloaded


def build_fomc_dataframe(schedule_df: pd.DataFrame, raw_fomc_dir: Path | None = None) -> pd.DataFrame:
    """Construye el DataFrame de documentos del FOMC a partir de `raw/fomc/` y el calendario."""
    rows: list[dict] = []
    for _, row in schedule_df.iterrows():
        html = ""
        if raw_fomc_dir is not None:
            p = Path(raw_fomc_dir) / f"{row['doc_id']}.html"
            if p.exists():
                html = p.read_text(encoding="utf-8", errors="ignore")
        rows.append(
            parse_fomc_document_html(
                html=html,
                ts_et=row["ts_et"],
                url=str(row["url"]),
                doc_type=str(row["event_type"]),
            )
        )
    if not rows:
        return pd.DataFrame(columns=["ts_utc", "time_known", "source", "category", "title", "summary", "url", "event_type"])
    return pd.DataFrame(rows).sort_values("ts_utc", kind="stable").reset_index(drop=True)


def format_macro_news_report(nyt_df: pd.DataFrame, fomc_df: pd.DataFrame) -> str:
    lines = [
        "# Informe de Fase 5: Noticias Macro (NYT Archive + FOMC)",
        "",
        "## 1. Resumen NYT Archive API",
    ]
    if nyt_df is not None and not nyt_df.empty:
        tk0_pct = 100.0 * float((nyt_df["time_known"] == 0).mean())
        lines.append(f"- **Total artículos NYT filtrados**: **{len(nyt_df):,}**")
        lines.append(f"- **Porcentaje con `time_known = 0` (medianoche ET/UTC o marca repetida anómala)**: **{tk0_pct:.2f} %**")
        lines.append("")
        tmp = nyt_df.copy()
        tmp["month"] = pd.to_datetime(tmp["ts_utc"], utc=True).dt.strftime("%Y-%m")
        by_m = tmp.groupby("month").agg(n=("title", "size"), tk0=("time_known", lambda s: 100.0 * float((s == 0).mean())))
        lines.append("| Mes | Artículos filtrados | `% time_known = 0` |")
        lines.append("|---|---|---|")
        for m, r in by_m.iterrows():
            lines.append(f"| `{m}` | {int(r['n']):,} | {r['tk0']:.1f} % |")
    else:
        lines.append("- Pendiente de descarga con `NYT_API_KEY` en `.env` (`python -m src.data.nyt --config configs/default.yaml`).")

    lines.extend([
        "",
        "## 2. Documentos del FOMC por año (2014-12 a 2025-12)",
        "",
    ])
    if fomc_df is not None and not fomc_df.empty:
        tmp_f = fomc_df.copy()
        tmp_f["year"] = pd.to_datetime(tmp_f["ts_utc"], utc=True).dt.tz_convert(NY_TZ).dt.year
        piv = tmp_f.groupby(["year", "event_type"]).size().unstack("event_type", fill_value=0)
        lines.append("| Año | `FOMC_DECISION` | `FOMC_MINUTES` | Total documentos FOMC |")
        lines.append("|---|---|---|---|")
        for y, r in piv.iterrows():
            n_dec = int(r.get("FOMC_DECISION", 0))
            n_min = int(r.get("FOMC_MINUTES", 0))
            lines.append(f"| {int(y)} | {n_dec} | {n_min} | **{n_dec + n_min}** |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description="Descarga y construye los registros macro del FOMC")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--offline", action="store_true", help="No realiza peticiones HTTP a federalreserve.gov")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config, args.overrides)
    paths = data_paths(cfg)

    sched = get_fomc_schedule(cfg.news.nyt.start, cfg.news.nyt.end)
    if not args.offline:
        download_fomc_documents(paths.raw_fomc_dir, sched)
    df_fomc = build_fomc_dataframe(sched, paths.raw_fomc_dir)
    return df_fomc


if __name__ == "__main__":
    main()
