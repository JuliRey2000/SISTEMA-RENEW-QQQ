"""Unión de la caché mensual de Alpha Vantage y normalización a la rejilla RTH.

Salida: `processed/qqq_30min.parquet` con `ts_close` (cierre de vela, tz
America/New_York), OHLCV, `session_date`, `bar_in_session`, `bars_in_session`
e `imputed`. Las velas ausentes se rellenan con el cierre anterior y volumen 0.

Uso: python -m src.data.ohlcv_loader --config configs/colab.yaml
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import pandas as pd

from src.config import data_paths, load_config
from src.data.calendar import NY_TZ, build_rth_grid

log = logging.getLogger(__name__)
PRICE_COLS = ["open", "high", "low", "close"]
BAR_LABELS = ("auto", "start", "end")


def load_monthly_cache(raw_dir: Path) -> pd.DataFrame:
    files = sorted(Path(raw_dir).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No hay parquets mensuales en {raw_dir}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)


def detect_bar_label(timestamps: pd.Series) -> str:
    """'start' si la primera vela típica de la sesión es 09:30; 'end' si es 10:00 (30m) o 09:31 (1m)."""
    ts = pd.to_datetime(timestamps)
    first_per_day = ts.groupby(ts.dt.date).min().dt.strftime("%H:%M")
    mode = first_per_day.mode().iloc[0]
    if mode == "09:30":
        return "start"
    if mode in ("10:00", "09:31"):
        return "end"
    raise ValueError(f"No se pudo detectar la etiqueta de vela: primera vela típica a las {mode}")


def normalize_ohlcv(
    raw: pd.DataFrame,
    grid: pd.DataFrame,
    bar_label: str = "auto",
    bar_minutes: int = 30,
    max_missing_per_session: int = 3,
) -> tuple[pd.DataFrame, str]:
    """Alinea el crudo a la rejilla, imputa huecos y descarta velas fuera de rejilla."""
    # Sin esta comprobación cualquier valor distinto de "auto" o "start" se comportaba como
    # "end" en silencio, desplazando media hora todas las velas de un proveedor etiquetado al
    # inicio (por ejemplo con una errata como "END" o "close").
    if bar_label not in BAR_LABELS:
        raise ValueError(f"bar_label debe ser uno de {BAR_LABELS}; se recibió: {bar_label!r}")
    df = raw.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])  # naive, hora de Nueva York
    label = detect_bar_label(df["timestamp"]) if bar_label == "auto" else bar_label
    if label == "start":
        df["timestamp"] = df["timestamp"] + pd.Timedelta(minutes=bar_minutes)
    df["ts_close"] = df["timestamp"].dt.tz_localize(NY_TZ, ambiguous="NaT", nonexistent="shift_forward")
    df = df.dropna(subset=["ts_close"]).drop(columns=["timestamp"])
    df = df.drop_duplicates("ts_close")

    merged = grid.merge(df[["ts_close", *PRICE_COLS, "volume"]], on="ts_close", how="left")
    merged["imputed"] = merged["close"].isna()
    merged["close"] = merged["close"].ffill()
    for col in ("open", "high", "low"):
        merged[col] = merged[col].fillna(merged["close"])
    merged["volume"] = merged["volume"].fillna(0).astype("int64")
    merged = merged.dropna(subset=["close"]).reset_index(drop=True)  # velas iniciales sin cierre previo

    per_session = merged.groupby("session_date")["imputed"].sum()
    for date, n_missing in per_session[per_session > max_missing_per_session].items():
        log.warning("Sesión %s con %d velas imputadas", date, int(n_missing))
    return merged, label


def build_processed(
    raw_dir: Path,
    out_path: Path,
    start: str,
    end: str,
    bar_label: str = "auto",
    bar_minutes: int = 30,
    provider: str = "alphavantage",
    source: str = "av_1m",
) -> pd.DataFrame:
    grid = build_rth_grid(start, end, bar_minutes)
    processed, label = normalize_ohlcv(load_monthly_cache(raw_dir), grid, bar_label, bar_minutes)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    processed.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, out_path)
    meta_payload = {"bar_label": label, "provider": provider, "source": source}
    out_path.with_suffix(".meta.json").write_text(json.dumps(meta_payload), encoding="utf-8")
    log.info("Escrito %s con %d velas (etiqueta de vela: %s, fuente: %s)", out_path, len(processed), label, source)
    return processed


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description="Normaliza la caché mensual a la rejilla RTH")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--asset", default=None, help="Activo específico (nq, qqq) o por defecto symbol + test_symbol")
    parser.add_argument("--source", default=None, choices=["av_1m", "av_30m", "databento"], help="Fuente cruda de 30m")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    paths = data_paths(cfg)
    logging.basicConfig(level=logging.INFO)

    if args.asset:
        assets = [args.asset.lower()]
    else:
        assets = [str(cfg.data.symbol).lower()]
        test_sym = cfg.data.get("test_symbol")
        if test_sym and str(test_sym).lower() not in assets:
            assets.append(str(test_sym).lower())

    provider = str(cfg.data.get("provider", "alphavantage")).lower()
    source = args.source or ("av_1m" if provider == "alphavantage" else "databento")

    last_df = pd.DataFrame()
    for asset in assets:
        if source == "av_1m":
            raw_1m_dir = paths.raw_av_dir(asset, "1min")
            raw_dir = paths.raw_av_dir(asset, "30min_from_1m")
            if raw_1m_dir.exists() and list(raw_1m_dir.glob("*.parquet")):
                from src.data.alphavantage import resample_av_1m_dir_to_30m

                resample_av_1m_dir_to_30m(raw_1m_dir, raw_dir, symbol=asset.upper(), bar_minutes=int(cfg.data.bar_minutes))
            eff_provider = "alphavantage"
        elif source == "av_30m":
            raw_dir = paths.raw_av_dir(asset, "30min")
            eff_provider = "alphavantage"
        else:
            raw_dir = paths.raw_30m_dir(asset)
            eff_provider = "databento"

        out_path = paths.processed_ohlcv_for(asset)
        if not raw_dir.exists() and asset != str(cfg.data.symbol).lower():
            log.warning("Directorio %s no encontrado para el activo secundario %s; se omite", raw_dir, asset)
            continue

        # Respaldo de referencia de Databento antes de regenerar qqq_30min.parquet desde Alpha Vantage
        if asset == "qqq" and eff_provider == "alphavantage" and out_path.exists() and not paths.processed_ohlcv_databento.exists():
            os.replace(out_path, paths.processed_ohlcv_databento)
            meta_old = out_path.with_suffix(".meta.json")
            if meta_old.exists():
                os.replace(meta_old, paths.processed_ohlcv_databento.with_suffix(".meta.json"))

        last_df = build_processed(
            raw_dir,
            out_path,
            cfg.data.start,
            cfg.data.end,
            cfg.data.bar_label,
            int(cfg.data.bar_minutes),
            provider=eff_provider,
            source=source,
        )
    return last_df


if __name__ == "__main__":
    main()
