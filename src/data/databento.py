"""Descarga histórica OHLCV-1m desde Databento para NQ (2015-2026) y QQQ (2018-2026).

Guarda cada mes de barras de 1 minuto (sesión completa 24h para reutilizar en
otros proyectos) en `raw/{activo}_1m/YYYY-MM.parquet` y genera en el acto las
velas RTH de 30 minutos (`09:30-16:00 ET`, etiquetadas al cierre `10:00-16:00`)
en `raw/{activo}_30min/YYYY-MM.parquet`, listas para `src.data.ohlcv_loader`.

El proceso es idempotente y reanudable: los meses que ya tienen su parquet en
`raw/{activo}_1m/` no se vuelven a pedir a Databento. Agrupa los meses faltantes
en tramos contiguos por año calendario para minimizar llamadas HTTP y consulta
el costo estimado antes de descargar.

Uso:
  python -m src.data.databento --config configs/colab.yaml
  python -m src.data.databento --config configs/colab.yaml --asset nq
  python -m src.data.databento --config configs/colab.yaml --cost-only
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd

from src.config import Config, data_paths, load_config
from src.data.alphavantage import CSV_COLUMNS, month_range
from src.data.calendar import NY_TZ

log = logging.getLogger(__name__)
COLUMNS_1M = ["ts_event", "open", "high", "low", "close", "volume", "symbol"]
PRICE_COLS = ["open", "high", "low", "close"]


@dataclass(frozen=True)
class DatabentoAssetSpec:
    name: str
    dataset: str
    symbol: str
    stype_in: str
    schema: str
    start: str
    end: str


@dataclass
class DatabentoDownloadReport:
    asset: str
    completed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    estimated_cost_usd: float = 0.0


FetchRangeFn = Callable[[DatabentoAssetSpec, str, str], pd.DataFrame]
CostFn = Callable[[DatabentoAssetSpec, str, str], float]


def specs_from_config(cfg: Config, asset_filter: str = "all") -> list[DatabentoAssetSpec]:
    db_cfg = cfg.databento
    all_specs = [
        DatabentoAssetSpec(
            name="nq",
            dataset=str(db_cfg.nq_dataset),
            symbol=str(db_cfg.nq_symbol),
            stype_in=str(db_cfg.nq_stype_in),
            schema=str(db_cfg.schema),
            start=str(db_cfg.nq_start),
            end=str(db_cfg.nq_end),
        ),
        DatabentoAssetSpec(
            name="qqq",
            dataset=str(db_cfg.qqq_dataset),
            symbol=str(db_cfg.qqq_symbol),
            stype_in=str(db_cfg.qqq_stype_in),
            schema=str(db_cfg.schema),
            start=str(db_cfg.qqq_start),
            end=str(db_cfg.qqq_end),
        ),
    ]
    target = asset_filter.lower().strip()
    if target == "all":
        return all_specs
    chosen = [s for s in all_specs if s.name == target]
    if not chosen:
        raise ValueError(f"Activo desconocido '{asset_filter}'; use 'nq', 'qqq' o 'all'")
    return chosen


def load_databento_key() -> str:
    """Obtiene DATABENTO_API_KEY de variables de entorno, .env o Secretos de Colab."""
    from dotenv import load_dotenv

    load_dotenv()
    key = os.environ.get("DATABENTO_API_KEY", "").strip()
    if not key and "google.colab" in sys.modules:
        try:
            from google.colab import userdata

            key = (userdata.get("DATABENTO_API_KEY") or "").strip()
        except Exception:
            key = ""
    if not key:
        raise RuntimeError("Falta DATABENTO_API_KEY en el entorno, en .env o en los secretos de Colab")
    return key


def normalize_1m_df(raw_df: pd.DataFrame, default_symbol: str = "") -> pd.DataFrame:
    """Normaliza un DataFrame `ohlcv-1m` de Databento a esquema uniforme en UTC."""
    if raw_df is None or raw_df.empty:
        return pd.DataFrame(columns=COLUMNS_1M)
    df = raw_df.copy()
    if "ts_event" not in df.columns:
        if df.index.name == "ts_event" or isinstance(df.index, pd.DatetimeIndex):
            df = df.reset_index()
            if "index" in df.columns and "ts_event" not in df.columns:
                df = df.rename(columns={"index": "ts_event"})
        elif "timestamp" in df.columns:
            df = df.rename(columns={"timestamp": "ts_event"})
        else:
            raise ValueError("El DataFrame de Databento no contiene 'ts_event' ni DatetimeIndex")

    missing = [c for c in (*PRICE_COLS, "volume") if c not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas OHLCV en la respuesta de Databento: {missing}")

    df["ts_event"] = pd.to_datetime(df["ts_event"], utc=True)
    for col in PRICE_COLS:
        df[col] = df[col].astype("float64")
    # Conversión defensiva por si una versión antigua del SDK entrega precios en punto fijo (1e-9)
    if len(df) > 0 and float(df["close"].dropna().abs().median()) > 1e6:
        for col in PRICE_COLS:
            df[col] = df[col] / 1e9

    df = df[df["close"].notna() & (df["close"] > 0)].copy()
    df["volume"] = df["volume"].fillna(0).astype("int64")
    if "symbol" not in df.columns:
        df["symbol"] = default_symbol
    else:
        df["symbol"] = df["symbol"].fillna(default_symbol).astype(str)

    df = df.drop_duplicates(subset=["ts_event"], keep="last").sort_values("ts_event").reset_index(drop=True)
    return df[COLUMNS_1M]


def resample_1m_to_30m(df_1m: pd.DataFrame, bar_minutes: int = 30) -> pd.DataFrame:
    """Agrega barras de 1 min (`ts_event` al inicio del minuto) a velas RTH de 30 min al cierre.

    Filtra exclusivamente el horario regular de Nueva York (`09:30 <= t < 16:00` de lunes a
    viernes) antes de agregar con `closed='left', label='right'`, de modo que la primera vela
    RTH recoge los minutos `09:30..09:59` y queda etiquetada a las `10:00:00` (etiqueta `end`),
    sin contaminación de premercado ni after-hours.
    """
    if df_1m is None or df_1m.empty:
        return pd.DataFrame(columns=CSV_COLUMNS)
    ts_ny = pd.to_datetime(df_1m["ts_event"], utc=True).dt.tz_convert(NY_TZ)
    mins_of_day = ts_ny.dt.hour * 60 + ts_ny.dt.minute
    in_rth = (ts_ny.dt.dayofweek < 5) & (mins_of_day >= 9 * 60 + 30) & (mins_of_day < 16 * 60)
    rth = df_1m.loc[in_rth, PRICE_COLS + ["volume"]].copy()
    if rth.empty:
        return pd.DataFrame(columns=CSV_COLUMNS)

    # Indexar en hora local sin zona antes de resamplear evita saltos por cambio de horario DST
    rth["ts_ny"] = ts_ny.loc[in_rth].dt.tz_localize(None)
    rth = rth.sort_values("ts_ny").set_index("ts_ny")
    agg = rth.resample(f"{bar_minutes}min", closed="left", label="right").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    )
    agg = agg.dropna(subset=["close"]).reset_index().rename(columns={"ts_ny": "timestamp"})
    agg["volume"] = agg["volume"].astype("int64")
    return agg[CSV_COLUMNS]


def _atomic_to_parquet(df: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, path)


def group_contiguous_months_by_year(months: list[str]) -> list[list[str]]:
    """Agrupa una lista ordenada de meses `YYYY-MM` en bloques contiguos dentro de cada año."""
    if not months:
        return []
    groups: list[list[str]] = [[months[0]]]
    for prev, curr in zip(months, months[1:]):
        p_per = pd.Period(prev, freq="M")
        c_per = pd.Period(curr, freq="M")
        if c_per.year == p_per.year and (c_per - p_per).n == 1:
            groups[-1].append(curr)
        else:
            groups.append([curr])
    return groups


def span_utc_bounds(first_month: str, last_month: str, spec_start: str, spec_end: str) -> tuple[str, str]:
    """Devuelve `(start_iso, end_iso)` en UTC para pedir un bloque de meses a Databento."""
    m_start = pd.Timestamp(f"{first_month}-01", tz="UTC")
    s_start = pd.Timestamp(spec_start, tz="UTC")
    start_ts = max(m_start, s_start)

    next_month = (pd.Period(last_month, freq="M") + 1).start_time.tz_localize("UTC")
    s_end_excl = pd.Timestamp(spec_end, tz="UTC") + pd.Timedelta(days=1)
    end_ts = min(next_month, s_end_excl)
    return start_ts.strftime("%Y-%m-%dT%H:%M:%SZ"), end_ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def make_databento_callbacks(api_key: str) -> tuple[FetchRangeFn, CostFn]:
    """Construye las funciones de descarga y de consulta de costo usando el SDK de Databento."""
    import databento as db

    client = db.Historical(api_key)
    dataset_ends: dict[str, pd.Timestamp] = {}

    def _clamp_end(dataset: str, end_iso: str) -> str:
        if dataset not in dataset_ends:
            try:
                rng = client.metadata.get_dataset_range(dataset=dataset)
                end_str = rng.get("end") if isinstance(rng, dict) else getattr(rng, "end", None)
                if end_str:
                    dataset_ends[dataset] = pd.Timestamp(end_str, tz="UTC") if pd.Timestamp(end_str).tzinfo is None else pd.Timestamp(end_str).tz_convert("UTC")
            except Exception:
                pass
        if dataset in dataset_ends:
            clamped = min(pd.Timestamp(end_iso), dataset_ends[dataset])
            return clamped.strftime("%Y-%m-%dT%H:%M:%SZ")
        return end_iso

    def fetch_range(spec: DatabentoAssetSpec, start_iso: str, end_iso: str) -> pd.DataFrame:
        adj_end = _clamp_end(spec.dataset, end_iso)
        if pd.Timestamp(start_iso) >= pd.Timestamp(adj_end):
            return pd.DataFrame(columns=COLUMNS_1M)
        data = client.timeseries.get_range(
            dataset=spec.dataset,
            symbols=[spec.symbol],
            schema=spec.schema,
            stype_in=spec.stype_in,
            start=start_iso,
            end=adj_end,
        )
        return data.to_df()

    def get_cost(spec: DatabentoAssetSpec, start_iso: str, end_iso: str) -> float:
        adj_end = _clamp_end(spec.dataset, end_iso)
        if pd.Timestamp(start_iso) >= pd.Timestamp(adj_end):
            return 0.0
        cost = client.metadata.get_cost(
            dataset=spec.dataset,
            symbols=[spec.symbol],
            schema=spec.schema,
            stype_in=spec.stype_in,
            start=start_iso,
            end=adj_end,
        )
        return float(cost)

    return fetch_range, get_cost


def download_asset_1m(
    spec: DatabentoAssetSpec,
    out_1m_dir: Path,
    out_30m_dir: Path,
    fetch_range: FetchRangeFn,
    get_cost: CostFn | None = None,
    bar_minutes: int = 30,
    cost_only: bool = False,
) -> DatabentoDownloadReport:
    """Descarga los meses faltantes de `spec`, guarda 1m completo y agrega 30m RTH."""
    out_1m_dir, out_30m_dir = Path(out_1m_dir), Path(out_30m_dir)
    out_1m_dir.mkdir(parents=True, exist_ok=True)
    out_30m_dir.mkdir(parents=True, exist_ok=True)

    report = DatabentoDownloadReport(asset=spec.name)
    months = month_range(spec.start, spec.end)
    missing_months: list[str] = []

    for month in months:
        p1m = out_1m_dir / f"{month}.parquet"
        p30m = out_30m_dir / f"{month}.parquet"
        if p1m.exists():
            if not p30m.exists() and not cost_only:
                df_cached = pd.read_parquet(p1m)
                df_30m = resample_1m_to_30m(df_cached, bar_minutes=bar_minutes)
                if not df_30m.empty:
                    _atomic_to_parquet(df_30m, p30m)
            report.skipped.append(month)
        else:
            missing_months.append(month)

    spans = group_contiguous_months_by_year(missing_months)
    if get_cost is not None and spans:
        total_cost = 0.0
        for span in spans:
            s_iso, e_iso = span_utc_bounds(span[0], span[-1], spec.start, spec.end)
            total_cost += get_cost(spec, s_iso, e_iso)
        report.estimated_cost_usd = round(total_cost, 4)
        log.info(
            "Activo %s (%s / %s): %d meses por descargar en %d llamadas | costo estimado: $%.4f USD",
            spec.name.upper(), spec.dataset, spec.symbol, len(missing_months), len(spans), report.estimated_cost_usd,
        )

    if cost_only or not spans:
        return report

    for span in spans:
        s_iso, e_iso = span_utc_bounds(span[0], span[-1], spec.start, spec.end)
        log.info("Descargando %s [%s .. %s] (%s -> %s)...", spec.name.upper(), span[0], span[-1], s_iso, e_iso)
        raw_df = fetch_range(spec, s_iso, e_iso)
        df_1m = normalize_1m_df(raw_df, default_symbol=spec.symbol)
        if df_1m.empty:
            log.warning("Tramo %s [%s .. %s] sin filas devueltas por Databento", spec.name.upper(), span[0], span[-1])
            continue
        ym_ny = df_1m["ts_event"].dt.tz_convert(NY_TZ).dt.strftime("%Y-%m")
        for month in span:
            sub_1m = df_1m.loc[ym_ny == month].reset_index(drop=True)
            if sub_1m.empty:
                continue
            _atomic_to_parquet(sub_1m, out_1m_dir / f"{month}.parquet")
            sub_30m = resample_1m_to_30m(sub_1m, bar_minutes=bar_minutes)
            if not sub_30m.empty:
                _atomic_to_parquet(sub_30m, out_30m_dir / f"{month}.parquet")
            report.completed.append(month)
        log.info(
            "Guardado %s [%s .. %s]: %d filas de 1 min repartidas en %d meses",
            spec.name.upper(), span[0], span[-1], len(df_1m), len(span),
        )
    return report


def main(argv: list[str] | None = None) -> list[DatabentoDownloadReport]:
    parser = argparse.ArgumentParser(description="Descarga OHLCV-1m de NQ y QQQ en Databento y agrega a 30 min RTH")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--asset", default="all", choices=["all", "nq", "qqq"], help="Activo a descargar (all, nq, qqq)")
    parser.add_argument("--cost-only", action="store_true", help="Solo consulta y muestra el costo en USD sin descargar")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config, args.overrides)
    paths = data_paths(cfg)
    specs = specs_from_config(cfg, args.asset)
    fetch_range, get_cost = make_databento_callbacks(load_databento_key())

    reports: list[DatabentoDownloadReport] = []
    for spec in specs:
        rep = download_asset_1m(
            spec=spec,
            out_1m_dir=paths.raw_1m_dir(spec.name),
            out_30m_dir=paths.raw_30m_dir(spec.name),
            fetch_range=fetch_range,
            get_cost=get_cost,
            bar_minutes=int(cfg.data.bar_minutes),
            cost_only=args.cost_only,
        )
        print(
            f"[{spec.name.upper()}] Meses descargados ahora: {len(rep.completed)} | "
            f"ya en caché: {len(rep.skipped)} | costo estimado: ${rep.estimated_cost_usd:.4f} USD"
        )
        if not args.cost_only and spec.stype_in == "continuous" and list(paths.raw_1m_dir(spec.name).glob("*.parquet")):
            from src.data.rolls import adjust_nq_directory

            rolls_path = paths.root / "processed" / f"{spec.name}_rolls.parquet"
            adjust_nq_directory(
                raw_1m_dir=paths.raw_1m_dir(spec.name),
                raw_30m_dir=paths.raw_30m_dir(spec.name),
                rolls_out_parquet=rolls_path,
                bar_minutes=int(cfg.data.bar_minutes),
            )
        reports.append(rep)
    return reports


if __name__ == "__main__":
    main()

