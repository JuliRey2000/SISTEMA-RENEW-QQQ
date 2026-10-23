"""Detección y ajuste causal por razón (ratio roll adjustment) para futuros continuos NQ.

En Databento, el contrato continuo por volumen `NQ.v.0` (`GLBX.MDP3`) cambia de
vencimiento trimestral (marzo H, junio M, septiembre U, diciembre Z) a las
`00:00:00 UTC` dentro de la ventana de rolado previa al tercer viernes del mes
de vencimiento, sin ajustar el salto de precio (*cost of carry*) entre el
contrato saliente y el entrante.

Este módulo:
1. Identifica en la serie `raw/nq_1m/*.parquet` el instante exacto de cada
   cambio trimestral (`00:00:00 UTC` en la ventana de rolado previa al tercer
   viernes de marzo, junio, septiembre y diciembre).
2. Calcula la razón exacta del salto entre el último cierre del contrato
   saliente (`23:59 UTC`) y la apertura del contrato entrante (`00:00 UTC`):
       step_ratio = open_raw[t_roll] / close_raw[t_roll - 1]
3. Construye el factor acumulado **causal hacia adelante** (`roll_factor`),
   que vale `1.0` al inicio de la serie (2015) y se divide por `step_ratio` en
   cada roll, garantizando:
   - Cero salto artificial en el minuto del cambio (`open_adj[t_roll] == close_adj[t_roll - 1]`).
   - Cero mirada al futuro (*no look-ahead bias*): el precio ajustado en `t`
     depende únicamente de los rolls ocurridos en `<= t`.
   - Conservación exacta de todos los retornos porcentuales e indicadores dentro
     de cada contrato, eliminando la contaminación del spread en `y65`,
     `overnight_gap`, `ret_1..13`, `ema_65_ratio` y `ffd_logclose`.
4. Actualiza de forma idempotente `raw/nq_1m/YYYY-MM.parquet` (conservando las
   columnas originales en `open_raw, high_raw, low_raw, close_raw` y `roll_factor`),
   regenera `raw/nq_30min/YYYY-MM.parquet` y guarda la tabla de auditoría en
   `processed/nq_rolls.parquet` y `processed/nq_rolls.csv`.

Uso:
  python -m src.data.rolls --config configs/default.yaml
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import data_paths, load_config
from src.data.databento import PRICE_COLS, _atomic_to_parquet, resample_1m_to_30m

log = logging.getLogger(__name__)
ROLL_MONTHS = (3, 6, 9, 12)
RAW_PRICE_COLS = ["open_raw", "high_raw", "low_raw", "close_raw"]


def third_friday_day(year: int, month: int) -> int:
    """Día del mes (15..21) correspondiente al tercer viernes de `(year, month)`."""
    first_day = pd.Timestamp(year=year, month=month, day=1)
    # weekday(): lunes=0 .. viernes=4 .. domingo=6
    days_to_first_friday = (4 - first_day.weekday()) % 7
    first_friday = 1 + days_to_first_friday
    return first_friday + 14


def detect_quarterly_rolls(df_1m: pd.DataFrame) -> pd.DataFrame:
    """Detecta los cambios de contrato trimestrales a las 00:00 UTC y calcula sus factores.

    En cada mes de vencimiento (3, 6, 9, 12), Databento evalúa el volumen diario y
    conmuta `NQ.v.0` a las `00:00:00 UTC` entre 12 días antes y el propio tercer
    viernes del mes. Como a las `00:00:00 UTC` (`19:00` o `20:00 ET`) Globex opera
    de forma continua sin pausa de mercado, el mayor salto instantáneo entre el
    cierre de las `23:59 UTC` y la apertura de las `00:00 UTC` dentro de esa ventana
    corresponde exactamente al spread entre el contrato saliente y el entrante.
    """
    if df_1m.empty:
        return pd.DataFrame(
            columns=["month", "ts_event", "prev_close_raw", "new_open_raw", "gap_pct", "step_ratio", "roll_factor"]
        )

    open_col = "open_raw" if "open_raw" in df_1m.columns else "open"
    close_col = "close_raw" if "close_raw" in df_1m.columns else "close"

    ts = pd.to_datetime(df_1m["ts_event"], utc=True)
    open_vals = df_1m[open_col].to_numpy(dtype=float)
    close_vals = df_1m[close_col].to_numpy(dtype=float)

    prev_close = np.empty_like(close_vals)
    prev_close[0] = np.nan
    prev_close[1:] = close_vals[:-1]
    gap = open_vals / prev_close - 1.0

    work = pd.DataFrame({
        "pos": np.arange(len(df_1m), dtype="int64"),
        "ts_event": ts,
        "year": ts.dt.year,
        "month_num": ts.dt.month,
        "day": ts.dt.day,
        "hour": ts.dt.hour,
        "minute": ts.dt.minute,
        "dow": ts.dt.dayofweek,
        "prev_close_raw": prev_close,
        "new_open_raw": open_vals,
        "gap": gap,
    })

    # Candidatos: 00:00 UTC en días hábiles de meses 3, 6, 9, 12 (excluyendo la apertura del domingo)
    cands = work[
        (work["pos"] > 0)
        & (work["month_num"].isin(ROLL_MONTHS))
        & (work["hour"] == 0)
        & (work["minute"] == 0)
        & (work["dow"].isin([0, 1, 2, 3, 4]))
    ].copy()

    rows: list[dict] = []
    cum_factor = 1.0
    for (year, month_num), grp in cands.groupby(["year", "month_num"], sort=True):
        tf_day = third_friday_day(int(year), int(month_num))
        # Ventana estándar de rolado CME: desde 11 días antes hasta el tercer viernes inclusive
        win = grp[(grp["day"] >= tf_day - 11) & (grp["day"] <= tf_day)]
        if win.empty:
            continue
        best = win.loc[win["gap"].abs().idxmax()]
        step_ratio = float(best["new_open_raw"]) / float(best["prev_close_raw"])
        cum_factor = cum_factor / step_ratio
        rows.append({
            "month": f"{int(year):04d}-{int(month_num):02d}",
            "ts_event": best["ts_event"],
            "prev_close_raw": float(best["prev_close_raw"]),
            "new_open_raw": float(best["new_open_raw"]),
            "gap_pct": float(100.0 * best["gap"]),
            "step_ratio": step_ratio,
            "roll_factor": cum_factor,
        })

    return pd.DataFrame(rows)


def apply_causal_roll_adjustment(df_1m: pd.DataFrame, rolls: pd.DataFrame) -> pd.DataFrame:
    """Aplica el factor causal acumulado `roll_factor` a `open, high, low, close`.

    Idempotente: si el DataFrame ya contiene `open_raw..close_raw`, recalcula siempre
    a partir de las columnas `*_raw`.
    """
    out = df_1m.copy()
    out["ts_event"] = pd.to_datetime(out["ts_event"], utc=True)
    out = out.sort_values("ts_event").reset_index(drop=True)

    for col, raw_col in zip(PRICE_COLS, RAW_PRICE_COLS):
        if raw_col not in out.columns:
            out[raw_col] = out[col].astype("float64")
        else:
            out[raw_col] = out[raw_col].astype("float64")

    factors = np.ones(len(out), dtype="float64")
    if not rolls.empty:
        ts_ns = out["ts_event"].dt.as_unit("ns").astype("int64").to_numpy()
        roll_ts_ns = pd.to_datetime(rolls["ts_event"], utc=True).dt.as_unit("ns").astype("int64").to_numpy()
        roll_facs = rolls["roll_factor"].to_numpy(dtype="float64")
        positions = np.searchsorted(ts_ns, roll_ts_ns, side="left")
        for idx, pos in enumerate(positions):
            next_pos = positions[idx + 1] if idx + 1 < len(positions) else len(out)
            factors[pos:next_pos] = roll_facs[idx]

    out["roll_factor"] = factors
    for col, raw_col in zip(PRICE_COLS, RAW_PRICE_COLS):
        out[col] = out[raw_col] * factors

    ordered_cols = [
        "ts_event", "open", "high", "low", "close", "volume", "symbol",
        "open_raw", "high_raw", "low_raw", "close_raw", "roll_factor",
    ]
    extra = [c for c in out.columns if c not in ordered_cols]
    return out[[c for c in ordered_cols if c in out.columns] + extra]


def adjust_nq_directory(
    raw_1m_dir: Path,
    raw_30m_dir: Path,
    rolls_out_parquet: Path | None = None,
    bar_minutes: int = 30,
) -> pd.DataFrame:
    """Lee todos los meses de `raw_1m_dir`, detecta rolls, ajusta 1m y regenera 30m."""
    raw_1m_dir, raw_30m_dir = Path(raw_1m_dir), Path(raw_30m_dir)
    files = sorted(raw_1m_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No se encontraron parquets de 1 min en {raw_1m_dir}")

    # Cargamos solo las columnas mínimas para detectar los rolls en toda la historia
    mini_parts: list[pd.DataFrame] = []
    for f in files:
        cols_avail = pd.read_parquet(f, columns=["ts_event"]).columns
        df_f = pd.read_parquet(f)
        open_c = "open_raw" if "open_raw" in df_f.columns else "open"
        close_c = "close_raw" if "close_raw" in df_f.columns else "close"
        mini_parts.append(
            pd.DataFrame({
                "ts_event": pd.to_datetime(df_f["ts_event"], utc=True),
                "open_raw": df_f[open_c].astype("float64"),
                "close_raw": df_f[close_c].astype("float64"),
            })
        )
    full_mini = pd.concat(mini_parts, ignore_index=True).sort_values("ts_event").reset_index(drop=True)
    rolls = detect_quarterly_rolls(full_mini)
    log.info("Detectados %d rolls trimestrales en %s", len(rolls), raw_1m_dir)

    if rolls_out_parquet is not None:
        rolls_out_parquet = Path(rolls_out_parquet)
        rolls_out_parquet.parent.mkdir(parents=True, exist_ok=True)
        rolls.to_parquet(rolls_out_parquet, index=False)
        rolls.to_csv(rolls_out_parquet.with_suffix(".csv"), index=False)

    # Aplicamos el ajuste mes a mes y regeneramos las velas RTH de 30 minutos
    raw_30m_dir.mkdir(parents=True, exist_ok=True)
    for f in files:
        df_month = pd.read_parquet(f)
        adj_month = apply_causal_roll_adjustment(df_month, rolls)
        _atomic_to_parquet(adj_month, f)
        df_30m = resample_1m_to_30m(adj_month, bar_minutes=bar_minutes)
        if not df_30m.empty:
            _atomic_to_parquet(df_30m, raw_30m_dir / f.name)

    log.info("Ajustados %d archivos mensuales en %s y regenerados en %s", len(files), raw_1m_dir, raw_30m_dir)
    return rolls


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description="Ajusta la serie NQ 1m y 30m por rolls trimestrales sin look-ahead")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--asset", default="nq")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config, args.overrides)
    paths = data_paths(cfg)
    asset = args.asset.lower()
    rolls_path = paths.root / "processed" / f"{asset}_rolls.parquet"
    rolls = adjust_nq_directory(
        raw_1m_dir=paths.raw_1m_dir(asset),
        raw_30m_dir=paths.raw_30m_dir(asset),
        rolls_out_parquet=rolls_path,
        bar_minutes=int(cfg.data.bar_minutes),
    )
    print(f"Rolls ajustados: {len(rolls)} | Tabla guardada en {rolls_path}")
    return rolls


if __name__ == "__main__":
    main()
