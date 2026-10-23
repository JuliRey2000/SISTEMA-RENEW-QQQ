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
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import requests

from src.config import data_paths, load_config
from src.data.calendar import NY_TZ, build_rth_grid

log = logging.getLogger(__name__)
BASE_URL = "https://www.alphavantage.co/query"
CSV_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]
DAILY_ADJUSTED_COLUMNS = [
    "timestamp", "open", "high", "low", "close",
    "adjusted_close", "volume", "dividend_amount", "split_coefficient",
]
FetchFn = Callable[[str, str], str]  # (symbol, "YYYY-MM") -> texto de la respuesta


@dataclass
class DownloadReport:
    completed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    pending: list[str] = field(default_factory=list)
    stop_reason: str | None = None


def _atomic_to_parquet(df: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def classify_response(text: str) -> str:
    """Distingue CSV válido de los mensajes JSON informativos o de límite de la API."""
    stripped = text.lstrip()
    if stripped.startswith("timestamp,"):
        return "csv"
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        return "other"
    if not isinstance(payload, dict):
        return "other"
    message = " ".join(str(v) for v in payload.values()).lower()
    if any(k in message for k in ("premium endpoint", "premium function", "premium plan", "premium membership")):
        return "premium_endpoint"
    if "Note" in payload or any(
        k in message
        for k in (
            "requests per day", "per second", "per minute", "rate limit",
            "call frequency", "75 calls", "25 requests", "5 calls", "spreading out",
        )
    ):
        return "rate_limit"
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
        response = session.get(BASE_URL, params=params, timeout=timeout)
        response.raise_for_status()
        return response.text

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
    """Descarga y cachea cada mes que falte con reintento ante rate_limit."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = DownloadReport()
    months = month_range(start, end)
    for i, month in enumerate(months):
        target = out_dir / f"{month}.parquet"
        if target.exists():
            report.skipped.append(month)
            continue
        text = fetch(symbol, month)
        kind = classify_response(text)
        attempt = 0
        while kind == "rate_limit" and attempt < max_retries:
            wait = retry_backoff_s * (2 ** attempt)
            log.warning("Rate limit en %s %s; reintento %d/%d tras %.1f s", symbol, month, attempt + 1, max_retries, wait)
            sleep_fn(wait)
            text = fetch(symbol, month)
            kind = classify_response(text)
            attempt += 1
        if kind != "csv":
            report.stop_reason = kind
            report.pending = [m for m in months[i:] if not (out_dir / f"{m}.parquet").exists()]
            return report
        _atomic_to_parquet(parse_csv(text), target)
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
    """Descarga la serie diaria completa (`TIME_SERIES_DAILY_ADJUSTED` o `TIME_SERIES_DAILY`) en `full.parquet`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "full.parquet"
    if target.exists():
        return target
    try:
        text = fetch(symbol)
    except TypeError:
        text = fetch(symbol, "")
    kind = classify_response(text)
    attempt = 0
    while kind == "rate_limit" and attempt < max_retries:
        sleep_fn(retry_backoff_s * (2 ** attempt))
        try:
            text = fetch(symbol)
        except TypeError:
            text = fetch(symbol, "")
        kind = classify_response(text)
        attempt += 1
    if kind != "csv":
        raise RuntimeError(f"Descarga diaria de {symbol} detenida por respuesta no CSV: {kind}")
    df = parse_daily_csv(text, adjusted=adjusted)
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


def format_validation_report(metrics: dict) -> str:
    return (
        "# Validación de precios de QQQ (Alpha Vantage)\n\n"
        "## 1. Sesiones 2014–2025 frente al calendario NYSE\n"
        f"- Sesiones esperadas NYSE: **{metrics['n_expected_sessions']}**\n"
        f"- Sesiones presentes: **{metrics['n_actual_sessions']}** (faltantes: **{metrics['missing_sessions']}**)\n"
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
    from dotenv import load_dotenv

    load_dotenv()
    key = os.environ.get("ALPHAVANTAGE_API_KEY", "").strip()
    if not key or key == "TU_KEY_AQUI":
        raise RuntimeError("Falta ALPHAVANTAGE_API_KEY válida en el entorno o en .env")
    return key


def main(argv: list[str] | None = None) -> DownloadReport:
    parser = argparse.ArgumentParser(description="Descarga mensual intradiaria y diaria de Alpha Vantage")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--interval", default=None, choices=["1min", "30min", "daily"], help="Intervalo específico o por defecto intraday_intervals")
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

    if args.interval == "daily":
        fetch_daily = make_http_fetch(api_key, function="TIME_SERIES_DAILY_ADJUSTED")
        out = download_daily(symbol, paths.raw_av_dir(symbol, "daily"), fetch_daily, adjusted=True)
        print(f"Serie diaria ajustada guardada en: {out}")
        return DownloadReport(completed=["daily"])

    intervals = [args.interval] if args.interval else list(cfg.data.get("intraday_intervals", [cfg.data.interval]))
    last_report = DownloadReport()
    for interval in intervals:
        out_dir = paths.raw_av_dir(symbol, interval)
        fetch = make_http_fetch(api_key, interval=interval, function="TIME_SERIES_INTRADAY")
        last_report = download_range(symbol, cfg.data.start, cfg.data.end, out_dir, fetch, sleep_s=sleep_s)
        print(
            f"[{symbol} {interval}] Meses completados ahora: {len(last_report.completed)} | "
            f"ya cacheados: {len(last_report.skipped)} | pendientes: {len(last_report.pending)}"
        )
        if interval == "1min":
            resample_av_1m_dir_to_30m(
                out_dir,
                paths.raw_av_dir(symbol, "30min_from_1m"),
                symbol=symbol,
                bar_minutes=int(cfg.data.bar_minutes),
            )
        if last_report.stop_reason:
            print(f"Detenido por: {last_report.stop_reason}. Pendientes: {last_report.pending[:5]}{' ...' if len(last_report.pending) > 5 else ''}")
            break
    return last_report


if __name__ == "__main__":
    main()
