"""Descarga mensual intradiaria y diaria de Alpha Vantage y validación de QQQ.

Una llamada por mes (`month=YYYY-MM`, `outputsize=full`, `extended_hours=false`,
`adjusted=true`), cacheada como parquet en `raw/av/{activo}_{intervalo}/YYYY-MM.parquet`.
El proceso es idempotente y reanudable con escritura atómica (`tmp` + `os.replace`).
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import requests

from src.config import data_paths, load_config, load_secret
from src.data.calendar import NY_TZ, build_rth_grid

log = logging.getLogger(__name__)
BASE_URL = "https://www.alphavantage.co/query"
CSV_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]
DAILY_ADJUSTED_COLUMNS = [
    "timestamp", "open", "high", "low", "close",
    "adjusted_close", "volume", "dividend_amount", "split_coefficient",
]
FetchFn = Callable[[str, str], str]  # (symbol, "YYYY-MM") -> texto de la respuesta


# Claves del JSON donde Alpha Vantage pone sus avisos. Solo se analiza ese texto:
# un `feed` de NEWS_SENTIMENT trae titulares con "Premium plan", "per second" o
# "215 Calls" que no son mensajes de la API.
MESSAGE_KEYS = ("Note", "Information", "Error Message")
_RATE_MARKERS = (
    "requests per day", "per second", "per minute", "rate limit", "call frequency", "spreading out",
)
_PREMIUM_MARKERS = ("premium endpoint", "premium function")
RETRYABLE_KINDS = ("rate_limit", "unknown_info")
_APIKEY_RE = re.compile(r"(?i)(apikey|api[-_]key)=[^&\s'\"]+")


class AlphaVantageError(RuntimeError):
    """Respuesta de Alpha Vantage que no trae datos; `kind` es el de `classify_response`."""

    def __init__(self, message: str, kind: str):
        super().__init__(message)
        self.kind = kind


@dataclass
class DownloadReport:
    completed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    pending: list[str] = field(default_factory=list)
    stop_reason: str | None = None
    stop_detail: str | None = None


def _atomic_to_parquet(df: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def redact_secret(text: object, secret: str | None = None) -> str:
    """Quita la API key de un texto antes de registrarlo o escribirlo en un informe."""
    out = _APIKEY_RE.sub(r"\1=***", str(text))
    if secret:
        out = out.replace(secret, "***")
    return out


def response_message(text: str) -> str:
    """Texto de los avisos (`Note`, `Information`, `Error Message`) de una respuesta JSON."""
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return str(text)[:300]
    if not isinstance(payload, dict):
        return str(text)[:300]
    return " ".join(str(payload[k]) for k in MESSAGE_KEYS if k in payload)


def classify_response(text: str) -> str:
    """Clasifica una respuesta de la API sin mirar nunca el contenido de los datos.

    - `csv`: serie de precios. `json_ok`: JSON con `feed` (NEWS_SENTIMENT), aunque esté vacío.
    - `error`: clave `Error Message` (símbolo o parámetros inválidos, key incorrecta).
    - `rate_limit`: límite por minuto, por segundo o diario (reintentable con espera).
    - `premium_endpoint`: la key no tiene acceso a ese endpoint.
    - `invalid_inputs`: `Information` de entradas inválidas (NEWS_SENTIMENT la devuelve para
      tickers que no reconoce).
    - `unknown_info`: `Information` sin frase conocida; quien llama lo reintenta y, si
      persiste, se detiene sin guardar nada.
    - `other`: cualquier otra cosa (HTML, JSON sin claves conocidas).
    """
    stripped = text.lstrip()
    if stripped.startswith("timestamp,"):
        return "csv"
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        return "other"
    if not isinstance(payload, dict):
        return "other"
    if isinstance(payload.get("feed"), list):
        return "json_ok"
    if "Error Message" in payload:
        return "error"
    message = " ".join(str(payload[k]) for k in MESSAGE_KEYS if k in payload).lower()
    # Los avisos de límite mencionan "premium plans" como reclamo comercial: se
    # comprueban antes que los de endpoint premium para que se reintenten.
    if "Note" in payload or any(k in message for k in _RATE_MARKERS):
        return "rate_limit"
    if any(k in message for k in _PREMIUM_MARKERS):
        return "premium_endpoint"
    if "invalid inputs" in message:
        return "invalid_inputs"
    if "Information" in payload:
        return "unknown_info"
    return "other"


def parse_csv(text: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(text))
    missing = [c for c in CSV_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV de Alpha Vantage sin columnas {missing}")
    if df.empty:
        raise ValueError("CSV de Alpha Vantage sin filas")
    df = df[CSV_COLUMNS].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.sort_values("timestamp").reset_index(drop=True)


def parse_daily_csv(text: str, adjusted: bool = True) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(text))
    expected = DAILY_ADJUSTED_COLUMNS if adjusted else CSV_COLUMNS
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"CSV diario de Alpha Vantage sin columnas {missing}")
    if df.empty:
        raise ValueError("CSV diario de Alpha Vantage sin filas")
    df = df[expected].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.sort_values("timestamp").reset_index(drop=True)


def month_range(start: str, end: str) -> list[str]:
    return [p.strftime("%Y-%m") for p in pd.period_range(start, end, freq="M")]


def http_get_text(
    session: requests.Session,
    params: dict[str, str],
    timeout: int = 60,
    max_retries: int = 4,
    retry_backoff_s: float = 5.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> str:
    """GET a la API con reintento ante fallos de red o HTTP 4xx/5xx.

    `requests` incluye la URL completa (con `apikey=`) en sus excepciones; aquí se
    relanza un RuntimeError con la key enmascarada y sin la excepción original encadenada.
    """
    secret = str(params.get("apikey", "")) or None
    last_error = ""
    for attempt in range(max_retries + 1):
        try:
            response = session.get(BASE_URL, params=params, timeout=timeout)
            response.raise_for_status()
            return response.text
        except requests.RequestException as exc:
            last_error = redact_secret(exc, secret)
            if attempt == max_retries:
                break
            wait = retry_backoff_s * (2 ** attempt)
            log.warning(
                "Fallo de red con Alpha Vantage (%s); reintento %d/%d tras %.0f s",
                last_error, attempt + 1, max_retries, wait,
            )
            sleep_fn(wait)
    raise RuntimeError(f"Alpha Vantage no respondió tras {max_retries + 1} intentos: {last_error}") from None


def make_http_fetch(
    api_key: str,
    interval: str = "30min",
    function: str = "TIME_SERIES_INTRADAY",
    timeout: int = 60,
    adjusted: bool = True,
) -> Callable[..., str]:
    session = requests.Session()

    def fetch(symbol: str, month: str = "") -> str:
        params: dict[str, str] = {
            "function": function,
            "symbol": symbol,
            "outputsize": "full",
            "datatype": "csv",
            "apikey": api_key,
        }
        if function == "TIME_SERIES_INTRADAY":
            params["interval"] = interval
            params["month"] = month
            params["extended_hours"] = "false"
            params["adjusted"] = "true" if adjusted else "false"
        return http_get_text(session, params, timeout=timeout)

    return fetch


def download_range(
    symbol: str,
    start: str,
    end: str,
    out_dir: Path,
    fetch: FetchFn,
    sleep_s: float = 0.85,
    sleep_fn: Callable[[float], None] = time.sleep,
    max_retries: int = 3,
    retry_backoff_s: float = 15.0,
) -> DownloadReport:
    """Descarga y cachea cada mes que falte con reintento ante rate_limit.

    Un mes solo se cachea si el CSV trae filas y todas pertenecen al mes pedido: un
    parquet cacheado no se vuelve a pedir nunca, así que un mes equivocado o vacío
    quedaría guardado para siempre. Ante cualquier otra respuesta se detiene sin
    escribir y deja el motivo en `stop_reason` y el texto de la API en `stop_detail`.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = DownloadReport()
    months = month_range(start, end)

    def _stop(i: int, reason: str, detail: str) -> DownloadReport:
        report.stop_reason = reason
        report.stop_detail = redact_secret(detail)[:300]
        report.pending = [m for m in months[i:] if not (out_dir / f"{m}.parquet").exists()]
        log.error("Descarga de %s detenida en %s por %s: %s", symbol, months[i], reason, report.stop_detail)
        return report

    for i, month in enumerate(months):
        target = out_dir / f"{month}.parquet"
        if target.exists():
            report.skipped.append(month)
            continue
        text = fetch(symbol, month)
        kind = classify_response(text)
        attempt = 0
        while kind in RETRYABLE_KINDS and attempt < max_retries:
            wait = retry_backoff_s * (2 ** attempt)
            log.warning("Rate limit en %s %s; reintento %d/%d tras %.1f s", symbol, month, attempt + 1, max_retries, wait)
            sleep_fn(wait)
            text = fetch(symbol, month)
            kind = classify_response(text)
            attempt += 1
        if kind != "csv":
            return _stop(i, kind, response_message(text))
        try:
            df = parse_csv(text)
        except ValueError as exc:
            return _stop(i, "empty_csv", str(exc))
        got_months = sorted(set(df["timestamp"].dt.strftime("%Y-%m")))
        if got_months != [month]:
            return _stop(i, "wrong_month", f"se pidió {month} y el CSV trae {got_months[:3]}")
        _atomic_to_parquet(df, target)
        report.completed.append(month)
        if sleep_s > 0 and i < len(months) - 1:
            sleep_fn(sleep_s)
    return report


def download_daily(
    symbol: str,
    out_dir: Path,
    fetch: Callable[..., str],
    adjusted: bool = True,
    max_retries: int = 3,
    retry_backoff_s: float = 15.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Path:
    """Descarga la serie diaria completa (`TIME_SERIES_DAILY_ADJUSTED` o `TIME_SERIES_DAILY`) en `full.parquet`.

    Lanza `AlphaVantageError` (con `kind`) si la respuesta no es un CSV con filas.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "full.parquet"
    if target.exists():
        return target

    def _call() -> str:
        try:
            return fetch(symbol)
        except TypeError:
            return fetch(symbol, "")

    text = _call()
    kind = classify_response(text)
    attempt = 0
    while kind in RETRYABLE_KINDS and attempt < max_retries:
        sleep_fn(retry_backoff_s * (2 ** attempt))
        text = _call()
        kind = classify_response(text)
        attempt += 1
    if kind != "csv":
        raise AlphaVantageError(
            f"Descarga diaria de {symbol} detenida por respuesta no CSV ({kind}): "
            f"{redact_secret(response_message(text))[:300]}",
            kind,
        )
    try:
        df = parse_daily_csv(text, adjusted=adjusted)
    except ValueError as exc:
        raise AlphaVantageError(f"Descarga diaria de {symbol}: {exc}", "empty_csv") from exc
    _atomic_to_parquet(df, target)
    return target


def av_1m_to_databento_1m(df_1m: pd.DataFrame, symbol: str = "QQQ") -> tuple[pd.DataFrame, str]:
    """Convierte barras de 1 min de Alpha Vantage a esquema Databento 1m (`ts_event` UTC al inicio del minuto)."""
    from src.data.databento import normalize_1m_df
    from src.data.ohlcv_loader import detect_bar_label

    if df_1m is None or df_1m.empty:
        return normalize_1m_df(pd.DataFrame(), default_symbol=symbol), "start"
    df = df_1m.copy()
    ts = pd.to_datetime(df["timestamp"])
    label = detect_bar_label(ts)
    if label == "end":
        ts = ts - pd.Timedelta(minutes=1)
    ts_ny = ts.dt.tz_localize(NY_TZ, ambiguous="NaT", nonexistent="shift_forward")
    df["ts_event"] = ts_ny.dt.tz_convert("UTC")
    df = df.dropna(subset=["ts_event"]).drop(columns=["timestamp"])
    return normalize_1m_df(df, default_symbol=symbol), label


def resample_av_1m_dir_to_30m(
    in_1m_dir: Path,
    out_30m_dir: Path,
    symbol: str = "QQQ",
    bar_minutes: int = 30,
) -> list[str]:
    """Reutiliza `resample_1m_to_30m` de `src/data/databento.py` para generar `raw/av/{symbol}_30min_from_1m/`."""
    from src.data.databento import resample_1m_to_30m

    in_1m_dir, out_30m_dir = Path(in_1m_dir), Path(out_30m_dir)
    out_30m_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for p1m in sorted(in_1m_dir.glob("*.parquet")):
        p30m = out_30m_dir / p1m.name
        if p30m.exists():
            continue
        raw_1m = pd.read_parquet(p1m)
        db_1m, _ = av_1m_to_databento_1m(raw_1m, symbol=symbol)
        df_30m = resample_1m_to_30m(db_1m, bar_minutes=bar_minutes)
        if not df_30m.empty:
            _atomic_to_parquet(df_30m, p30m)
            written.append(p1m.stem)
    return written


def validate_qqq_av(
    processed_av: pd.DataFrame,
    grid_expected: pd.DataFrame,
    av_30m_direct: pd.DataFrame | None = None,
    databento_30m: pd.DataFrame | None = None,
    daily_adjusted: pd.DataFrame | None = None,
) -> dict:
    """Calcula las 4 validaciones obligatorias de Fase 1 para `reports/qqq_av_validation.md`."""
    expected_sessions = set(pd.to_datetime(grid_expected["session_date"]).dt.date)
    actual_sessions = set(pd.to_datetime(processed_av["session_date"]).dt.date) if not processed_av.empty else set()
    # El procesado es un left-merge de la rejilla, así que contiene todas las sesiones aunque
    # el proveedor no haya dado ninguna vela: una sesión imputada por completo también falta.
    fully_imputed: set = set()
    if not processed_av.empty:
        per_sess = processed_av.groupby("session_date")["imputed"].agg(["sum", "size"])
        fully_imputed = set(pd.to_datetime(per_sess.index[per_sess["sum"] == per_sess["size"]]).date)
    actual_sessions -= fully_imputed
    missing_sessions = sorted(expected_sessions - actual_sessions)
    n_bars = len(processed_av)
    n_imputed = int(processed_av["imputed"].sum()) if n_bars else 0
    imputed_pct = 100.0 * n_imputed / max(n_bars, 1)
    per_session_imp = processed_av.groupby("session_date")["imputed"].sum() if n_bars else pd.Series(dtype=int)
    sessions_gt3_imputed = {str(k): int(v) for k, v in per_session_imp[per_session_imp > 3].items()}

    corr_1m_vs_30m = float("nan")
    median_diff_bps_1m_vs_30m = float("nan")
    if av_30m_direct is not None and not av_30m_direct.empty and not processed_av.empty:
        from src.data.ohlcv_loader import normalize_ohlcv

        norm_30m, _ = normalize_ohlcv(av_30m_direct, grid_expected)
        merged = processed_av[["ts_close", "close"]].merge(
            norm_30m[["ts_close", "close"]], on="ts_close", suffixes=("_1m", "_30m")
        )
        if len(merged) > 1:
            r1 = np.log(merged["close_1m"] / merged["close_1m"].shift(1)).dropna()
            r2 = np.log(merged["close_30m"] / merged["close_30m"].shift(1)).dropna()
            corr_1m_vs_30m = float(np.corrcoef(r1, r2)[0, 1]) if np.std(r1) > 0 and np.std(r2) > 0 else 1.0
            median_diff_bps_1m_vs_30m = float(np.median(np.abs(r1 - r2)) * 1e4)

    corr_av_vs_db = float("nan")
    mean_vol_av = float(processed_av["volume"].mean()) if not processed_av.empty else float("nan")
    mean_vol_db = float(databento_30m["volume"].mean()) if databento_30m is not None and not databento_30m.empty else float("nan")
    non_dividend_step_days: list[str] = []
    if databento_30m is not None and not databento_30m.empty and not processed_av.empty:
        m_db = processed_av[["ts_close", "session_date", "close", "volume"]].merge(
            databento_30m[["ts_close", "close", "volume"]], on="ts_close", suffixes=("_av", "_db")
        )
        if len(m_db) > 1:
            r_av = np.log(m_db["close_av"] / m_db["close_av"].shift(1)).dropna()
            r_db = np.log(m_db["close_db"] / m_db["close_db"].shift(1)).dropna()
            corr_av_vs_db = float(np.corrcoef(r_av, r_db)[0, 1]) if np.std(r_av) > 0 and np.std(r_db) > 0 else 1.0
            daily_ratio = m_db.groupby("session_date").apply(
                lambda g: float((g["close_av"] / g["close_db"]).median()), include_groups=False
            )
            ratio_change = daily_ratio.pct_change().abs().dropna()
            step_dates = {str(d) for d, chg in ratio_change[ratio_change > 0.001].items()}
            if daily_adjusted is not None and not daily_adjusted.empty:
                div_dates = {
                    str(pd.Timestamp(d).date())
                    for d in daily_adjusted.loc[daily_adjusted["dividend_amount"] > 0, "timestamp"]
                }
                non_dividend_step_days = sorted(step_dates - div_dates)
            else:
                non_dividend_step_days = sorted(step_dates)

    daily_close_median_diff_bps = float("nan")
    if daily_adjusted is not None and not daily_adjusted.empty and not processed_av.empty:
        last_bar = processed_av.sort_values("ts_close").groupby("session_date").last().reset_index()
        last_bar["date"] = pd.to_datetime(last_bar["session_date"]).dt.date
        d_df = daily_adjusted.copy()
        d_df["date"] = pd.to_datetime(d_df["timestamp"]).dt.date
        m_daily = last_bar.merge(d_df[["date", "adjusted_close", "close"]], on="date", how="inner")
        if not m_daily.empty:
            rel_diff = np.abs(m_daily["close_x"] - m_daily["adjusted_close"]) / m_daily["adjusted_close"]
            daily_close_median_diff_bps = float(np.median(rel_diff) * 1e4)

    return {
        "n_expected_sessions": len(expected_sessions),
        "n_actual_sessions": len(actual_sessions),
        "missing_sessions": len(missing_sessions),
        "missing_session_dates": missing_sessions,
        "n_bars": n_bars,
        "n_imputed": n_imputed,
        "imputed_pct": imputed_pct,
        "sessions_gt3_imputed": sessions_gt3_imputed,
        "corr_1m_vs_30m": corr_1m_vs_30m,
        "median_diff_bps_1m_vs_30m": median_diff_bps_1m_vs_30m,
        "corr_av_vs_databento": corr_av_vs_db,
        "mean_vol_av": mean_vol_av,
        "mean_vol_databento": mean_vol_db,
        "non_dividend_step_days": non_dividend_step_days,
        "daily_close_median_diff_bps": daily_close_median_diff_bps,
    }


def validation_verdicts(metrics: dict) -> dict[str, bool | None]:
    """Umbrales de la Fase 1 (Sección 3 de la spec); None = no evaluable por falta de datos."""

    def _check(value: float, ok: Callable[[float], bool]) -> bool | None:
        return None if value is None or np.isnan(value) else bool(ok(value))

    return {
        "sesiones_completas": metrics["missing_sessions"] == 0 and metrics["n_bars"] > 0,
        "imputadas_lt_0_5_pct": metrics["n_bars"] > 0 and metrics["imputed_pct"] < 0.5,
        "corr_1m_vs_30m_gt_0_999": _check(metrics["corr_1m_vs_30m"], lambda v: v > 0.999),
        "diff_1m_vs_30m_lt_0_5_pb": _check(metrics["median_diff_bps_1m_vs_30m"], lambda v: v < 0.5),
        "corr_av_vs_databento_gt_0_99": _check(metrics["corr_av_vs_databento"], lambda v: v > 0.99),
    }


def format_validation_report(metrics: dict) -> str:
    verdicts = validation_verdicts(metrics)
    labels = {True: "PASA", False: "FALLA", None: "NO EVALUABLE (faltan datos)"}
    verdict_lines = "".join(f"- `{name}`: **{labels[ok]}**\n" for name, ok in verdicts.items())
    missing_dates = [str(d) for d in metrics.get("missing_session_dates", [])]
    return (
        "# Validación de precios de QQQ (Alpha Vantage)\n\n"
        "## 0. Veredicto\n"
        f"{verdict_lines}\n"
        "## 1. Sesiones 2014–2025 frente al calendario NYSE\n"
        f"- Sesiones esperadas NYSE: **{metrics['n_expected_sessions']}**\n"
        f"- Sesiones presentes: **{metrics['n_actual_sessions']}** (faltantes: **{metrics['missing_sessions']}**)\n"
        f"- Sesiones faltantes o sin ninguna vela real: `{missing_dates[:20] or 'ninguna'}`"
        f"{' ...' if len(missing_dates) > 20 else ''}\n"
        f"- Velas totales: **{metrics['n_bars']}** | Imputadas: **{metrics['n_imputed']}** (**{metrics['imputed_pct']:.4f} %**)\n"
        f"- Sesiones con > 3 velas imputadas: `{metrics['sessions_gt3_imputed'] or 'ninguna'}`\n\n"
        "## 2. 30 min agregado desde 1 min vs 30 min directo de Alpha Vantage\n"
        f"- Correlación de retornos logarítmicos: **{metrics['corr_1m_vs_30m']:.6f}** (umbral > 0.999)\n"
        f"- Diferencia absoluta mediana de retornos: **{metrics['median_diff_bps_1m_vs_30m']:.4f} pb** (umbral < 0.5 pb)\n\n"
        "## 3. Alpha Vantage vs `processed/qqq_30min_databento.parquet` (2018-05 a 2025-12)\n"
        f"- Correlación de retornos de 30 min: **{metrics['corr_av_vs_databento']:.6f}** (umbral > 0.99)\n"
        f"- Volumen medio por vela 30 min (Alpha Vantage consolidado SIP): **{metrics['mean_vol_av']:,.1f}**\n"
        f"- Volumen medio por vela 30 min (Databento `XNAS.ITCH`): **{metrics['mean_vol_databento']:,.1f}**\n"
        f"- Saltos de razón de precios fuera de fechas ex-dividendo: `{metrics['non_dividend_step_days'] or 'ninguno'}`\n\n"
        "## 4. Cierres diarios de 1 min vs `TIME_SERIES_DAILY_ADJUSTED`\n"
        f"- Diferencia relativa mediana de cierre diario ajustado: **{metrics['daily_close_median_diff_bps']:.4f} pb**\n"
    )


def load_api_key() -> str:
    """ALPHAVANTAGE_API_KEY del entorno, de `.env` o de los Secretos de Colab."""
    key = load_secret("ALPHAVANTAGE_API_KEY")
    if not key:
        raise RuntimeError("Falta ALPHAVANTAGE_API_KEY válida en el entorno, en .env o en los Secretos de Colab")
    return key


def main(argv: list[str] | None = None) -> DownloadReport:
    parser = argparse.ArgumentParser(description="Descarga mensual intradiaria y diaria de Alpha Vantage")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--interval", default=None, choices=["1min", "30min", "daily"], help="Intervalo específico o por defecto intraday_intervals")
    parser.add_argument("--intervals", default=None, help="Lista separada por comas, p. ej. 1min,30min,daily")
    parser.add_argument("--validate", action="store_true", help="Ejecuta la validación y escribe reports/qqq_av_validation.md")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config, args.overrides)
    paths = data_paths(cfg)
    symbol = str(cfg.data.symbol)

    if args.validate:
        from src.data.ohlcv_loader import load_monthly_cache

        grid = build_rth_grid(cfg.data.start, cfg.data.end, int(cfg.data.bar_minutes))
        proc_av = pd.read_parquet(paths.processed_ohlcv_for(symbol)) if paths.processed_ohlcv_for(symbol).exists() else pd.DataFrame()
        av_30m_dir = paths.raw_av_dir(symbol, "30min")
        av_30m = load_monthly_cache(av_30m_dir) if av_30m_dir.exists() and list(av_30m_dir.glob("*.parquet")) else None
        db_30m = pd.read_parquet(paths.processed_ohlcv_databento) if paths.processed_ohlcv_databento.exists() else None
        daily_path = paths.raw_av_dir(symbol, "daily") / "full.parquet"
        daily_df = pd.read_parquet(daily_path) if daily_path.exists() else None
        metrics = validate_qqq_av(proc_av, grid, av_30m, db_30m, daily_df)
        out_report = Path("reports/qqq_av_validation.md")
        out_report.parent.mkdir(parents=True, exist_ok=True)
        out_report.write_text(format_validation_report(metrics), encoding="utf-8")
        return DownloadReport()

    api_key = load_api_key()
    sleep_s = max(float(cfg.data.request_sleep_s), 0.85)

    if args.intervals:
        intervals = [x.strip() for x in str(args.intervals).split(",") if x.strip()]
        unknown = [x for x in intervals if x not in ("1min", "30min", "daily")]
        if unknown:
            parser.error(f"--intervals admite 1min, 30min y daily; se recibió {unknown}")
    elif args.interval:
        intervals = [args.interval]
    else:
        intervals = list(cfg.data.get("intraday_intervals", [cfg.data.interval]))

    last_report = DownloadReport()
    for interval in intervals:
        if interval == "daily":
            fetch_daily = make_http_fetch(api_key, function="TIME_SERIES_DAILY_ADJUSTED")
            out = download_daily(symbol, paths.raw_av_dir(symbol, "daily"), fetch_daily, adjusted=True)
            print(f"Serie diaria ajustada guardada en: {out}")
            last_report.completed.append("daily")
            continue
        out_dir = paths.raw_av_dir(symbol, interval)
        fetch = make_http_fetch(api_key, interval=interval, function="TIME_SERIES_INTRADAY")
        report = download_range(symbol, cfg.data.start, cfg.data.end, out_dir, fetch, sleep_s=sleep_s)
        print(
            f"[{symbol} {interval}] Meses completados ahora: {len(report.completed)} | "
            f"ya cacheados: {len(report.skipped)} | pendientes: {len(report.pending)}"
        )
        if interval == "1min":
            resample_av_1m_dir_to_30m(
                out_dir,
                paths.raw_av_dir(symbol, "30min_from_1m"),
                symbol=symbol,
                bar_minutes=int(cfg.data.bar_minutes),
            )
        last_report = report
        if report.stop_reason:
            print(
                f"Detenido por: {report.stop_reason} ({report.stop_detail}). "
                f"Pendientes: {report.pending[:5]}{' ...' if len(report.pending) > 5 else ''}"
            )
            break
    return last_report


if __name__ == "__main__":
    # Código de salida distinto de 0 si la descarga quedó a medias, para que un
    # encadenado de comandos del runbook no siga con meses pendientes.
    sys.exit(1 if main().stop_reason else 0)
