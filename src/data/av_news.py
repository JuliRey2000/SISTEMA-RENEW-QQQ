"""Descarga y normalización de Alpha Vantage NEWS_SENTIMENT (Sección 6 de la spec).

Incluye:
- Sonda `--probe` para verificar la fecha de inicio de cobertura en `reports/av_news_probe.md`.
- Descarga mensual por ticker candidato (con alias) y por topic de `news.av.topics` con
  partición recursiva de ventanas cuando `len(feed) == 1000`, hasta el minuto.
- Normalización y deduplicación por URL hacia `processed/news_av.parquet`.

La descarga pide todos los símbolos candidatos, no solo los del universo `U`: si `U`
se corrige después de cancelar la suscripción, las noticias que no se bajaron ya no
se pueden recuperar. `U` se aplica al normalizar, que se puede repetir sin red con
`--normalize-only`.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import requests

from src.config import data_paths, load_config
from src.data.alphavantage import (
    RETRYABLE_KINDS,
    classify_response,
    http_get_text,
    load_api_key,
    redact_secret,
    response_message,
)
from src.data.calendar import NY_TZ
from src.data.fnspid import load_universe_tickers
from src.data.universe import CANDIDATE_ENTITIES, TICKER_TO_ENTITY

log = logging.getLogger(__name__)
FEED_LIMIT = 1000
CALLS_FILE = "_calls.json"

# Hechos con hora pública exacta (ET) para contrastar que `time_published` es UTC.
# Si la API diera hora de Nueva York, los titulares aparecerían 4-5 h antes del hecho.
TZ_CHECK_EVENTS: tuple[tuple[str, str, str], ...] = (
    ("FOMC mantiene tipos", "2024-05-01 14:00", r"\bfed\b.*\b(?:holds?|keeps?|leaves?)\b.*\brates?\b"),
    ("IPC de mayo de 2024", "2024-06-12 08:30", r"\b(?:cpi|inflation)\b.*\b(?:cool|cools|cooled|eases|eased|slows|slowed|unchanged|flat)\b"),
    ("FOMC recorta 50 pb", "2024-09-18 14:00", r"\bfed\b.*\b(?:cuts?|lowers?|slashes)\b.*\b(?:rates?|half|50)\b"),
    ("FOMC recorta 25 pb", "2024-12-18 14:00", r"\bfed\b.*\b(?:cuts?|lowers?)\b.*\brates?\b"),
    ("Empleo de julio de 2024", "2024-08-02 08:30", r"\b(?:jobs report|payrolls?|unemployment rate)\b.*\b(?:114|weak|miss|slow|slows|rises|rose|jumps|4\.3)\b"),
)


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
    session: requests.Session | None = None,
) -> Callable[[dict], dict]:
    """Devuelve `fetch(params) -> payload` que siempre trae una lista `feed` o lanza.

    - Un JSON con `feed` es válido sea cual sea el texto de sus titulares.
    - `Information: Invalid inputs` (ticker que la API no reconoce) se devuelve como
      ventana vacía marcada con `_av_info`, para no repetir la llamada y poder listarla
      en el informe.
    - Límites de tasa, avisos desconocidos y cuerpos ilegibles (`other`: HTML de pasarela,
      JSON cortado o vacío; en la descarga real apareció uno suelto tras ~7 500 llamadas)
      se reintentan con espera; si persisten, o ante un `Error Message` o un endpoint
      premium, se lanza RuntimeError y no se guarda nada.
    """
    session = session or requests.Session()
    retryable = (*RETRYABLE_KINDS, "other")

    def fetch_params(extra_params: dict) -> dict:
        params = {
            "function": "NEWS_SENTIMENT",
            "apikey": api_key,
            **extra_params,
        }
        attempt = 0
        while True:
            text = http_get_text(session, params, timeout=timeout, sleep_fn=sleep_fn)
            kind = classify_response(text)
            if kind == "json_ok":
                return json.loads(text)
            message = redact_secret(response_message(text), api_key)[:300]
            if kind == "other":
                message = f"cuerpo ilegible de {len(text)} caracteres"
            if kind == "invalid_inputs":
                return {"feed": [], "_av_info": message}
            if kind in retryable and attempt < max_retries:
                wait = retry_backoff_s * (2 ** attempt)
                log.warning("NEWS_SENTIMENT respondió %s (%s); reintento %d/%d tras %.1f s", kind, message, attempt + 1, max_retries, wait)
                sleep_fn(wait)
                attempt += 1
                continue
            raise RuntimeError(f"NEWS_SENTIMENT detenido por {kind}: {message}")

    return fetch_params


def run_probe(fetch_fn: Callable[[dict], dict], report_path: Path) -> dict:
    """Sonda de cobertura (AAPL y economy_monetary desde 2015-01-01) y de volumen diario.

    Falla si alguna de las dos consultas de cobertura no trae artículos: sin ellos no se
    puede afirmar nada sobre D4, y antes el informe decía "coherente con D4" con una key
    inválida o un límite de tasa.
    """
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
    inconclusive = t_aapl is None or t_macro is None
    before_cutoff = any(t is not None and t < cutoff for t in (t_aapl, t_macro))
    if inconclusive:
        verdict = "SONDA NO CONCLUYENTE (alguna consulta no devolvió artículos)"
    else:
        verdict = "SÍ (REVISAR D4)" if before_cutoff else "No (coherente con D4)"

    lines = [
        "# Sonda de Cobertura Alpha Vantage `NEWS_SENTIMENT`",
        "",
        f"- **`tickers=AAPL` (`sort=EARLIEST`, `time_from=20150101T0000`)**: `{t_aapl}`",
        f"- **`topics=economy_monetary` (`sort=EARLIEST`, `time_from=20150101T0000`)**: `{t_macro}`",
        f"- **¿Empieza antes de `2022-03-01`?**: `{verdict}`",
        "",
    ]

    # Volumen de un día concreto: si una consulta diaria devuelve 1000 artículos, la descarga
    # tendrá que partir ventanas dentro del día y el número de llamadas será mucho mayor.
    volume: dict[str, int] = {}
    if not inconclusive and not before_cutoff:
        lines += ["## Volumen de un día (2024-06-12, `limit=1000`)", ""]
        for kind, name in (("tickers", "AAPL"), ("topics", "financial_markets")):
            res = fetch_fn({kind: name, "time_from": "20240612T0000", "time_to": "20240612T2359", "sort": "EARLIEST", "limit": str(FEED_LIMIT)})
            feed = res.get("feed") or []
            volume[name] = len(feed)
            ts = parse_av_timestamp(pd.Series([item.get("time_published", "") for item in feed], dtype=object)).dropna()
            span = f"`{ts.min()}` .. `{ts.max()}`" if not ts.empty else "sin artículos"
            saturated = " — **SATURADA: habrá partición dentro del día**" if len(feed) >= FEED_LIMIT else ""
            lines.append(f"- **`{kind}={name}`**: {len(feed)} artículos ({span}){saturated}")
        lines.append("")

    _atomic_write_text(report_path, "\n".join(lines))
    if inconclusive:
        raise RuntimeError(
            "Sonda no concluyente: alguna consulta de cobertura no devolvió artículos "
            f"(AAPL={t_aapl}, economy_monetary={t_macro}; avisos de la API: "
            f"{res_aapl.get('_av_info')!r}, {res_macro.get('_av_info')!r}). No lances la descarga."
        )
    if before_cutoff:
        raise RuntimeError(
            f"ALERTA: La cobertura de Alpha Vantage NEWS_SENTIMENT empieza antes de 2022-03 "
            f"(AAPL={t_aapl}, economy_monetary={t_macro}). Deteniendo ejecución según Sección 6 (cambia D4)."
        )
    return {
        "aapl_earliest": str(t_aapl) if t_aapl is not None else None,
        "macro_earliest": str(t_macro) if t_macro is not None else None,
        "day_volume": volume,
    }


def _fmt_minute(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y%m%dT%H%M")


def _split_window(start: pd.Timestamp, end: pd.Timestamp) -> tuple[tuple[pd.Timestamp, pd.Timestamp], tuple[pd.Timestamp, pd.Timestamp]] | None:
    """Parte `[start, end]` (minutos inclusivos) en dos mitades, o None si ya es de un minuto.

    Las ventanas de más de un día se parten en límites de día; las de un día, por minutos.
    """
    days = (end.normalize() - start.normalize()).days
    if days >= 1:
        mid_day = start.normalize() + pd.Timedelta(days=days // 2)
        return (start, mid_day + pd.Timedelta(hours=23, minutes=59)), (mid_day + pd.Timedelta(days=1), end)
    minutes = int((end - start).total_seconds() // 60)
    if minutes < 1:
        return None
    mid = start + pd.Timedelta(minutes=minutes // 2)
    return (start, mid), (mid + pd.Timedelta(minutes=1), end)


def _download_window(
    out_dir: Path,
    target_kind: str,
    target_name: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    fetch_json: Callable[[str, str, str, str], dict],
    sleep_s: float,
    sleep_fn: Callable[[float], None],
) -> int:
    t_from, t_to = _fmt_minute(start), _fmt_minute(end)
    target_file = out_dir / f"{t_from}_{t_to}.json"
    if target_file.exists():
        return 0

    halves = _split_window(start, end)
    # Si ya existen subventanas en disco para este tramo, descendemos directamente sin pedir el padre
    if halves is not None and any(out_dir.glob(f"{t_from}_*.json")):
        return sum(
            _download_window(out_dir, target_kind, target_name, a, b, fetch_json, sleep_s, sleep_fn)
            for a, b in halves
        )

    payload = fetch_json(target_kind, target_name, t_from, t_to)
    calls = 1
    if sleep_s > 0:
        sleep_fn(sleep_s)

    feed = payload.get("feed") if isinstance(payload, dict) else None
    if not isinstance(feed, list):
        # Nunca se persiste una respuesta sin `feed`: quedaría como ventana hecha y vacía.
        raise RuntimeError(f"Respuesta sin `feed` para {target_kind}={target_name} [{t_from}..{t_to}]; no se guarda")
    if payload.get("_av_info"):
        log.warning("Ventana %s=%s [%s..%s] sin datos según la API: %s", target_kind, target_name, t_from, t_to, payload["_av_info"])

    if len(feed) >= FEED_LIMIT:
        if halves is not None:
            log.info("Ventana %s [%s..%s] devolvió >=%d artículos; se parte", target_name, t_from, t_to, FEED_LIMIT)
            return calls + sum(
                _download_window(out_dir, target_kind, target_name, a, b, fetch_json, sleep_s, sleep_fn)
                for a, b in halves
            )
        # Un solo minuto saturado: no se puede partir más. Se guarda marcado para el informe.
        log.warning("Ventana de 1 minuto saturada (%s=%s %s): %d artículos, puede estar truncada", target_kind, target_name, t_from, len(feed))
        payload = {**payload, "_av_truncated": True}

    _atomic_write_text(target_file, json.dumps(payload))
    return calls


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
    """Descarga los días `[dt_from, dt_to]` y parte la ventana por la mitad si devuelve 1000 artículos.

    Con `sort=EARLIEST` una respuesta saturada conserva solo los 1000 artículos más
    tempranos, así que una ventana de un día saturada perdería justo el final del día
    UTC (la sesión de EE. UU.). Por eso la partición sigue dentro del día, hasta el minuto.
    Devuelve el número de llamadas hechas.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = pd.Timestamp(dt_from).normalize()
    end = pd.Timestamp(dt_to).normalize() + pd.Timedelta(hours=23, minutes=59)
    return _download_window(out_dir, target_kind, target_name, start, end, fetch_json, sleep_s, sleep_fn)


def scan_raw_windows(raw_av_news_dir: Path) -> dict:
    """Recuento de ventanas en disco: totales, vacías según la API, truncadas e ilegibles."""
    stats = {"windows": 0, "api_empty": [], "truncated": [], "unreadable": []}
    for f in sorted(Path(raw_av_news_dir).rglob("*.json")):
        if f.name.startswith("_"):
            continue
        rel = f"{f.parent.name}/{f.stem}"
        try:
            payload = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            stats["unreadable"].append(rel)
            continue
        stats["windows"] += 1
        if not isinstance(payload.get("feed"), list):
            stats["unreadable"].append(rel)
        elif payload.get("_av_info"):
            stats["api_empty"].append(rel)
        elif payload.get("_av_truncated"):
            stats["truncated"].append(rel)
    return stats


def normalize_av_news(
    raw_av_news_dir: Path,
    out_path: Path,
    universe_tickers: frozenset[str],
    relevance_min: float = 0.25,
) -> pd.DataFrame:
    """Lee todos los crudos de `raw/av_news/`, deduplica por URL y escribe `processed/news_av.parquet`."""
    raw_av_news_dir = Path(raw_av_news_dir)
    files = sorted(f for f in raw_av_news_dir.rglob("*.json") if not f.name.startswith("_"))
    seen_keys: set[str] = set()
    rows: list[dict] = []
    n_unreadable = n_empty_title = 0

    for f in files:
        try:
            payload = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            n_unreadable += 1
            log.warning("JSON ilegible en %s; se omite", f)
            continue
        if not isinstance(payload, dict) or not isinstance(payload.get("feed"), list):
            n_unreadable += 1
            log.warning("Crudo sin `feed` en %s; se omite", f)
            continue
        for item in payload["feed"]:
            url = str(item.get("url") or "").strip()
            title = str(item.get("title") or "").strip()
            t_pub = str(item.get("time_published") or "").strip()
            if not title:
                n_empty_title += 1
                continue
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
    n_bad_ts = int(df["ts_utc"].isna().sum())
    # Medianoche UTC exacta = la fuente solo publicó la fecha (misma convención que FNSPID):
    # con hora "conocida", 00:00 UTC son las 19-20 h ET del día anterior y el artículo
    # entraría en velas previas a su publicación. La regla D7 lo lleva al final de su día.
    raw_time = df["time_published"].str.slice(9).str.ljust(6, "0")
    df["time_known"] = (raw_time != "000000").astype("int8")
    if n_unreadable or n_empty_title or n_bad_ts:
        log.warning(
            "AV news: %d crudos ilegibles o sin feed, %d artículos sin título y %d con time_published inválido descartados",
            n_unreadable, n_empty_title, n_bad_ts,
        )
    df = df[df["ts_utc"].notna()].drop(columns=["time_published"]).sort_values("ts_utc", kind="stable").reset_index(drop=True)
    df.insert(0, "article_id", np.arange(len(df), dtype="int64"))
    df = df[cols]
    _atomic_to_parquet(df, out_path)
    return df


_TITLE_YEAR = r"\b(20[0-3]\d)\b"


def sanitize_av_news(
    news: pd.DataFrame,
    intraday_time: bool = False,
    drop_publishers: list[str] | tuple[str, ...] = (),
) -> pd.DataFrame:
    """Aplica a `news_av.parquet` las reglas de fecha decididas con la descarga real (2026-12-04).

    Idempotente; no repite llamadas a la API ni toca el parquet.

    - Editores vetados (`news.av.drop_publishers`): páginas que se reescriben y conservan
      un sello antiguo (fichas de MarketBeat tituladas "... 2026" con sello de 2018) o
      informes de mercado intemporales. Su texto es posterior a su sello.
    - Titulares que citan un año posterior al de su sello: misma contaminación en
      cualquier editor. Descarta también previsiones legítimas ("... by 2030"); es el
      precio de no dejar pasar texto del futuro.
    - `intraday_time=False`: se quita la hora y el sello pasa a la medianoche UTC de su día
      de calendario UTC, igual que FNSPID, de modo que D7 lo asigna a la primera vela de
      la sesión siguiente a ese día. La hora de `time_published` no es la de publicación:
      las notas de cierre de MarketWatch (reales ~16:30 ET) llegan selladas 16:30 "UTC",
      el comunicado de resultados de NVIDIA del 2025-11-19 (21:20 UTC) llega sellado
      07:36, y la hora más frecuente del día se desplaza de un trimestre a otro.
    """
    if news is None or news.empty:
        return news
    out = news.copy()
    out["ts_utc"] = pd.to_datetime(out["ts_utc"], utc=True)
    n0 = len(out)
    banned = {str(p).strip().lower() for p in drop_publishers}
    if banned and "publisher" in out.columns:
        out = out[~out["publisher"].astype(str).str.strip().str.lower().isin(banned)]
    n1 = len(out)
    title_year = pd.to_numeric(
        out["title"].astype(str).str.extractall(_TITLE_YEAR)[0], errors="coerce"
    ).groupby(level=0).max().reindex(out.index)
    out = out[~(title_year > out["ts_utc"].dt.year)]
    n2 = len(out)
    if not intraday_time:
        out["ts_utc"] = out["ts_utc"].dt.normalize()
        out["time_known"] = np.int8(0)
    log.info(
        "AV news saneado: %d -> %d artículos (%d de editores vetados, %d con titular de un año posterior al sello); hora intradía %s",
        n0, n2, n0 - n1, n1 - n2, "conservada" if intraday_time else "descartada",
    )
    return out.reset_index(drop=True)


def check_time_published_utc(df: pd.DataFrame, window_h: float = 12.0) -> dict:
    """Contrasta que `time_published` es UTC con hechos de hora pública conocida (spec, Sección 6).

    Para cada hecho busca el primer titular que lo enuncia en ±`window_h` horas y mide su
    adelanto o retraso frente a la hora oficial. Si la API diera hora ET etiquetada como
    UTC, los titulares aparecerían unas 4-5 h antes del hecho.
    """
    rows = []
    if df is not None and not df.empty:
        ts = pd.to_datetime(df["ts_utc"], utc=True)
        titles = df["title"].astype(str)
        for name, when_et, pattern in TZ_CHECK_EVENTS:
            official = pd.Timestamp(when_et, tz=NY_TZ).tz_convert("UTC")
            in_window = (ts >= official - pd.Timedelta(hours=window_h)) & (ts <= official + pd.Timedelta(hours=window_h))
            hits = ts[in_window & titles.str.contains(pattern, case=False, regex=True)]
            offset = float((hits.min() - official).total_seconds() / 60.0) if not hits.empty else float("nan")
            rows.append({"event": name, "official_utc": str(official), "n_matches": int(len(hits)), "first_offset_min": offset})
    offsets = [r["first_offset_min"] for r in rows if not np.isnan(r["first_offset_min"])]
    if len(offsets) < 3:
        verdict = "NO CONCLUYENTE (menos de 3 hechos con titulares)"
    elif float(np.median(offsets)) < -120.0:
        verdict = "SOSPECHA DE HORA ET: los titulares preceden al hecho en horas; NO usar la hora intradía"
    else:
        verdict = "compatible con UTC"
    return {"events": rows, "median_offset_min": float(np.median(offsets)) if offsets else float("nan"), "verdict": verdict}


def top10_entities_from_weights(weights_path: Path, start_month: str = "2024-01", end_month: str = "2025-12") -> list[str]:
    """Entidades que estuvieron en el top 10 de peso proxy algún mes del rango."""
    if not Path(weights_path).exists():
        return []
    w = pd.read_parquet(weights_path)
    w = w[(w["month"] >= start_month) & (w["month"] <= end_month)]
    if w.empty:
        return []
    rank = w.groupby("month")["weight"].rank(ascending=False, method="first")
    return sorted(w.loc[rank <= 10, "entity"].unique())


def missing_top10_months(df: pd.DataFrame, top10_entities: list[str]) -> list[str]:
    """Pares `entidad:mes` de 2024–2025 sin ningún artículo (sumando los alias de la entidad)."""
    if not top10_entities:
        return []
    months = [p.strftime("%Y-%m") for p in pd.period_range("2024-01", "2025-12", freq="M")]
    counts: dict[tuple[str, str], int] = {}
    if df is not None and not df.empty:
        tmp = df[df["category"] == "company"]
        month = pd.to_datetime(tmp["ts_utc"], utc=True).dt.strftime("%Y-%m")
        exploded = pd.DataFrame({"month": month, "symbols": tmp["symbols"]}).explode("symbols").dropna()
        exploded["entity"] = exploded["symbols"].map(lambda t: TICKER_TO_ENTITY.get(str(t), str(t)))
        counts = exploded.groupby(["entity", "month"]).size().to_dict()
    return [f"{e}:{m}" for e in top10_entities for m in months if counts.get((e, m), 0) == 0]


def format_av_news_report(
    df: pd.DataFrame,
    n_calls: int,
    top10_entities: list[str] | None = None,
    n_calls_total: int | None = None,
    window_stats: dict | None = None,
    tz_check: dict | None = None,
) -> str:
    lines = [
        "# Informe de Fase 4: Alpha Vantage `NEWS_SENTIMENT`",
        "",
        f"- **Llamadas API empleadas en esta ejecución**: **{n_calls}**",
    ]
    if n_calls_total is not None:
        lines.append(f"- **Llamadas API acumuladas (todas las ejecuciones)**: **{n_calls_total}**")
    lines += [
        f"- **Artículos únicos normalizados (`processed/news_av.parquet`)**: **{len(df):,}**",
        f"  - `category = company`: **{int((df['category'] == 'company').sum()) if not df.empty else 0:,}**",
        f"  - `category = macro_av` (solo ablación): **{int((df['category'] == 'macro_av').sum()) if not df.empty else 0:,}**",
        "",
    ]
    if window_stats is not None:
        lines += [
            "## Ventanas descargadas",
            "",
            f"- **Ventanas en disco**: **{window_stats['windows']}**",
            f"- **Vacías según la API (`Invalid inputs`)**: **{len(window_stats['api_empty'])}** `{window_stats['api_empty'][:15]}`",
            f"- **Ventanas de 1 minuto saturadas (posible truncado)**: **{len(window_stats['truncated'])}** `{window_stats['truncated'][:15]}`",
            f"- **Crudos ilegibles o sin `feed`**: **{len(window_stats['unreadable'])}** `{window_stats['unreadable'][:15]}`",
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
            lines.append("| Ticker | Total |")
            lines.append("|---|---|")
            for tk, row in pivot.iterrows():
                lines.append(f"| `{tk}` | {int(row.sum()):,} |")
            lines.append("")
            for year in sorted({str(c)[:4] for c in pivot.columns}):
                year_cols = [c for c in pivot.columns if str(c).startswith(year)]
                lines.append(f"### {year}")
                lines.append("")
                lines.append("| Ticker | " + " | ".join(str(c)[5:] for c in year_cols) + " |")
                lines.append("|---|" + "---:|" * len(year_cols))
                for tk, row in pivot[year_cols].iterrows():
                    lines.append(f"| `{tk}` | " + " | ".join(str(int(v)) for v in row) + " |")
                lines.append("")

    if top10_entities:
        missing_pairs = missing_top10_months(df, top10_entities)
        lines.append(f"- **Top 10 de 2024–2025 comprobado**: `{top10_entities}`")
        lines.append(f"- **Meses de 2024–2025 sin artículos para algún top 10**: `{missing_pairs or 'ninguno'}`")
    else:
        lines.append(
            "- **Meses de 2024–2025 sin artículos para algún top 10**: NO COMPROBADO "
            "(falta `processed/ndx_weights_monthly.parquet`; ejecuta antes la etapa del universo)"
        )
    lines.append("")

    if tz_check is not None:
        lines += [
            "## Contraste de zona horaria de `time_published`",
            "",
            f"- **Veredicto**: **{tz_check['verdict']}** (adelanto/retraso mediano del primer titular: {tz_check['median_offset_min']:.0f} min)",
            "",
            "| Hecho | Hora oficial (UTC) | Titulares | Primer titular respecto del hecho (min) |",
            "|---|---|---:|---:|",
        ]
        for r in tz_check["events"]:
            off = "-" if np.isnan(r["first_offset_min"]) else f"{r['first_offset_min']:+.0f}"
            lines.append(f"| {r['event']} | `{r['official_utc']}` | {r['n_matches']} | {off} |")
        lines.append("")
    return "\n".join(lines)


def _bump_calls(raw_av_news_dir: Path, n_calls: int) -> int:
    """Acumula las llamadas entre ejecuciones (una reanudación empieza de 0)."""
    path = Path(raw_av_news_dir) / CALLS_FILE
    total = 0
    if path.exists():
        try:
            total = int(json.loads(path.read_text(encoding="utf-8")).get("calls", 0))
        except (OSError, ValueError, json.JSONDecodeError):
            total = 0
    total += int(n_calls)
    if n_calls:
        _atomic_write_text(path, json.dumps({"calls": total}))
    return total


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description="Descarga y normaliza Alpha Vantage NEWS_SENTIMENT")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--probe", action="store_true", help="Ejecuta solo la sonda de cobertura inicial")
    parser.add_argument("--normalize-only", action="store_true", help="Solo normaliza los JSON crudos ya descargados")
    parser.add_argument("--only", default="all", choices=["all", "tickers", "topics"], help="Descargar solo tickers o solo topics")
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
            return fetch_fn({kind: name, "time_from": t_from, "time_to": t_to, "sort": "EARLIEST", "limit": str(FEED_LIMIT)})

        periods = pd.period_range(cfg.news.av.start, cfg.news.av.end, freq="M")
        # Todos los símbolos candidatos (no solo U): primero los tickers, que son lo imprescindible.
        download_tickers = sorted({t for c in CANDIDATE_ENTITIES for t in c.tickers} | set(u_tickers))
        targets: list[tuple[str, str, Path]] = []
        if args.only in ("all", "tickers"):
            targets += [("tickers", tk, paths.raw_av_news_dir / tk) for tk in download_tickers]
        if args.only in ("all", "topics"):
            targets += [("topics", str(tp), paths.raw_av_news_dir / f"topic_{tp}") for tp in cfg.news.av.topics]
        try:
            for kind, name, out_dir in targets:
                for per in periods:
                    n_calls += download_window_recursive(
                        out_dir, kind, name, per.start_time.normalize(), per.end_time.normalize(),
                        fetch_window, sleep_s=sleep_s,
                    )
        finally:
            _bump_calls(paths.raw_av_news_dir, n_calls)

    df = normalize_av_news(
        paths.raw_av_news_dir,
        paths.news_av,
        u_tickers,
        relevance_min=float(cfg.news.av.relevance_min),
    )
    top10 = top10_entities_from_weights(paths.ndx_weights)
    report_path = Path("reports/av_news.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        format_av_news_report(
            df,
            n_calls=n_calls,
            top10_entities=top10,
            n_calls_total=_bump_calls(paths.raw_av_news_dir, 0),
            window_stats=scan_raw_windows(paths.raw_av_news_dir),
            tz_check=check_time_published_utc(df),
        ),
        encoding="utf-8",
    )
    missing = missing_top10_months(df, top10)
    if missing:
        log.error("Top 10 con meses de 2024-2025 sin artículos: %s", missing[:20])
    df.attrs["missing_top10_months"] = missing
    return df


if __name__ == "__main__":
    # Salida distinta de 0 si algún top 10 tiene un mes de 2024-2025 sin artículos:
    # es la comprobación que hay que pasar antes de cancelar la suscripción.
    sys.exit(1 if main().attrs.get("missing_top10_months") else 0)
