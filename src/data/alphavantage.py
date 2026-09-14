"""Descarga mensual del histórico intradiario de Alpha Vantage.

Una llamada por mes (`month=YYYY-MM`, `outputsize=full`, `extended_hours=false`,
`adjusted=true`), cacheada como parquet en `raw/qqq_30min/YYYY-MM.parquet`.
El proceso es idempotente: los meses ya cacheados no se piden. Cuando la API
responde JSON en vez de CSV se clasifica el motivo (endpoint premium, límite
de peticiones u otro) y se termina limpiamente informando qué meses faltan.

Uso: python -m src.data.alphavantage --config configs/colab.yaml
"""
from __future__ import annotations

import argparse
import io
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd
import requests

from src.config import data_paths, load_config

BASE_URL = "https://www.alphavantage.co/query"
CSV_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]
FetchFn = Callable[[str, str], str]  # (symbol, "YYYY-MM") -> texto de la respuesta


@dataclass
class DownloadReport:
    completed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    pending: list[str] = field(default_factory=list)
    stop_reason: str | None = None


def classify_response(text: str) -> str:
    """Distingue CSV válido de los mensajes JSON informativos de la API."""
    stripped = text.lstrip()
    if stripped.startswith("timestamp,"):
        return "csv"
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        return "other"
    message = " ".join(str(v) for v in payload.values()).lower()
    if "premium endpoint" in message:
        return "premium_endpoint"
    if any(k in message for k in ("requests per day", "per second", "rate limit", "call frequency")):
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


def month_range(start: str, end: str) -> list[str]:
    return [p.strftime("%Y-%m") for p in pd.period_range(start, end, freq="M")]


def make_http_fetch(api_key: str, interval: str = "30min", timeout: int = 60) -> FetchFn:
    session = requests.Session()

    def fetch(symbol: str, month: str) -> str:
        params = {
            "function": "TIME_SERIES_INTRADAY",
            "symbol": symbol,
            "interval": interval,
            "month": month,
            "outputsize": "full",
            "extended_hours": "false",
            "adjusted": "true",
            "datatype": "csv",
            "apikey": api_key,
        }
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
    sleep_s: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> DownloadReport:
    """Descarga y cachea cada mes que falte. Se detiene ante el primer mensaje no CSV."""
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
        if kind != "csv":
            report.stop_reason = kind
            report.pending = [m for m in months[i:] if not (out_dir / f"{m}.parquet").exists()]
            return report
        parse_csv(text).to_parquet(target, index=False)
        report.completed.append(month)
        if sleep_s > 0 and i < len(months) - 1:
            sleep_fn(sleep_s)
    return report


def load_api_key() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    key = os.environ.get("ALPHAVANTAGE_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Falta ALPHAVANTAGE_API_KEY en el entorno o en .env")
    return key


def main(argv: list[str] | None = None) -> DownloadReport:
    parser = argparse.ArgumentParser(description="Descarga mensual intradiaria de Alpha Vantage")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    paths = data_paths(cfg)
    fetch = make_http_fetch(load_api_key(), cfg.data.interval)
    report = download_range(cfg.data.symbol, cfg.data.start, cfg.data.end, paths.raw_dir, fetch, cfg.data.request_sleep_s)
    print(f"Meses completados ahora: {len(report.completed)} | ya cacheados: {len(report.skipped)} | pendientes: {len(report.pending)}")
    if report.stop_reason:
        print(f"Detenido por: {report.stop_reason}. Pendientes: {report.pending[:5]}{' ...' if len(report.pending) > 5 else ''}")
    return report


if __name__ == "__main__":
    main()
