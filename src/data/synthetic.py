"""Bundle de datos: sintético en memoria (modo smoke) o real desde data_root.

El bundle sintético genera un paseo aleatorio OHLCV sobre una rejilla NYSE
real, artículos en las 4 categorías/segmentos (`company_in`, `company_off`,
`macro_in`, `macro_off`), pesos de entidad (`entity_weight`), artículos sin
hora conocida (`time_known = 0`, regla D7), probabilidades Dirichlet y
embeddings normales fp16. Permite ejecutar el pipeline completo en CPU en
menos de un minuto.
"""
from __future__ import annotations

import json
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DataPaths
from src.data.alignment import align_news
from src.data.calendar import build_rth_grid
from src.data.embeddings import load_embeddings

log = logging.getLogger(__name__)


@dataclass
class DataBundle:
    ohlcv: pd.DataFrame
    aligned: pd.DataFrame
    probs: pd.DataFrame
    emb: np.ndarray
    bar_label: str = "unknown"
    test_ohlcv: pd.DataFrame | None = None
    train_symbol: str = "QQQ"
    test_symbol: str = "QQQ"


def make_synthetic_ohlcv(grid: pd.DataFrame, seed: int = 0, vol: float = 0.002) -> pd.DataFrame:
    """Paseo aleatorio en log-precio sobre la rejilla, con el esquema de processed/qqq_30min.parquet."""
    rng = np.random.default_rng(seed)
    n = len(grid)
    log_close = np.log(300.0) + np.cumsum(rng.normal(0.0, vol, n))
    close = np.exp(log_close)
    open_ = np.concatenate([[close[0]], close[:-1]]) * np.exp(rng.normal(0, vol / 4, n))
    spread = np.abs(rng.normal(0, vol, n)) * close
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    volume = rng.lognormal(mean=13.0, sigma=0.4, size=n).astype("int64")
    df = grid.copy()
    df["open"], df["high"], df["low"], df["close"], df["volume"] = open_, high, low, close, volume
    df["imputed"] = False
    return df


def make_synthetic_bundle(n_bars: int, n_articles: int, start: str, seed: int = 0, d_emb: int = 768) -> DataBundle:
    rng = np.random.default_rng(seed)
    end = (pd.Timestamp(start) + pd.Timedelta(days=int(n_bars / 13 * 1.6) + 10)).strftime("%Y-%m-%d")
    grid = build_rth_grid(start, end).head(n_bars).reset_index(drop=True)
    if len(grid) < n_bars:
        raise ValueError("Rango de fechas insuficiente para n_bars")
    ohlcv = make_synthetic_ohlcv(grid, seed=seed)
    t0 = grid["ts_close"].iloc[0].tz_convert("UTC") - pd.Timedelta(days=1)
    # Dejar margen antes de la última sesión para que los artículos con time_known=0 (D 23:59:59 ET) tengan vela futura
    last_bar_idx = max(0, len(grid) - 14)
    t1 = grid["ts_close"].iloc[last_bar_idx].tz_convert("UTC")
    if t1 <= t0:
        t1 = grid["ts_close"].iloc[-1].tz_convert("UTC") - pd.Timedelta(hours=1)
    ts = t0 + pd.to_timedelta(rng.uniform(0, (t1 - t0).total_seconds(), n_articles), unit="s")
    ts = pd.Series(ts).dt.floor("s")
    midnight = rng.uniform(size=n_articles) < 0.2
    if n_articles >= 4 and not midnight.any():
        midnight[0] = True
    # Fijar los artículos sin hora a las 05:00 UTC (medianoche EST) de su fecha ET para cumplir D7
    ts_et_midnight = ts.dt.tz_convert("America/New_York").dt.floor("D").dt.tz_convert("UTC")
    ts = ts.where(~midnight, ts_et_midnight)

    categories = np.where(rng.uniform(size=n_articles) < 0.65, "company", "macro")
    if n_articles >= 4:
        # Garantizar presencia de ambas categorías en horario y fuera de horario
        rth_bar_ts = grid["ts_close"].iloc[min(2, len(grid) - 1)].tz_convert("UTC") - pd.Timedelta(minutes=10)
        off_bar_ts = grid["ts_close"].iloc[0].tz_convert("UTC") - pd.Timedelta(hours=3)
        ts.iloc[0] = rth_bar_ts
        ts.iloc[1] = off_bar_ts
        ts.iloc[2] = rth_bar_ts
        ts.iloc[3] = off_bar_ts
        midnight[:3] = False
        categories[0] = "company"
        categories[1] = "company"
        categories[2] = "macro"
        categories[3] = "macro"

    sources = np.where(categories == "company", "fnspid", "nyt")
    weights = np.where(
        categories == "macro",
        1.0,
        rng.uniform(0.02, 0.15, size=n_articles),
    ).astype(np.float32)

    news = pd.DataFrame({
        "article_id": np.arange(n_articles),
        "ts_utc": ts,
        "time_known": (~midnight).astype("int8"),
        "category": categories,
        "source": sources,
        "entity_weight": weights,
    })
    aligned = align_news(news, grid)
    probs_raw = rng.dirichlet(np.ones(3), size=n_articles).astype(np.float32)
    probs = pd.DataFrame({
        "article_id": np.arange(n_articles),
        "p_pos": probs_raw[:, 0],
        "p_neg": probs_raw[:, 1],
        "p_neu": probs_raw[:, 2],
    })
    emb = rng.normal(size=(n_articles, d_emb)).astype(np.float16)
    return DataBundle(ohlcv=ohlcv, aligned=aligned, probs=probs, emb=emb, bar_label="synthetic")


def resolve_emb_path(emb_cls: Path, local_cache: str | Path | None) -> Path:
    """Ruta del memmap de embeddings a mapear, copiándolo antes a disco local si procede.

    Cada muestra indexa cientos de filas de 768 fp16 al azar; con `data.root` en Drive el
    memmap se leería por FUSE en cada acceso, lo que domina el tiempo de una época. Cuando
    `data.emb_local_cache` está definido, el archivo se copia una vez al disco local de la
    sesión y se mapea la copia. Una copia previa del mismo tamaño en bytes y no más antigua
    que el original se reutiliza.
    """
    emb_cls = Path(emb_cls)
    if not local_cache:
        return emb_cls
    cache_dir = Path(local_cache)
    cache_dir.mkdir(parents=True, exist_ok=True)
    local = cache_dir / emb_cls.name
    size_mb = emb_cls.stat().st_size / 1e6
    # `copy2` conserva la fecha de modificación: si el original se regeneró después (mismo
    # tamaño, otro contenido) su fecha es posterior y la copia se rehace.
    fresh = local.exists() and local.stat().st_mtime >= emb_cls.stat().st_mtime
    if fresh and local.stat().st_size == emb_cls.stat().st_size:
        log.info("Embeddings ya en la caché local %s (%.1f MB); se mapea la copia existente", local, size_mb)
        return local
    log.info("Copiando embeddings a la caché local %s (%.1f MB); se mapeará la copia", local, size_mb)
    shutil.copy2(emb_cls, local)
    return local


def load_real_bundle(
    paths: DataPaths,
    emb_local_cache: str | Path | None = None,
    train_symbol: str = "qqq",
    test_symbol: str | None = None,
) -> DataBundle:
    train_sym = str(train_symbol or "qqq").lower()
    train_path = paths.processed_ohlcv_for(train_sym)
    if not train_path.exists() and paths.processed_ohlcv.exists():
        train_path = paths.processed_ohlcv
        train_sym = "qqq"
    ohlcv = pd.read_parquet(train_path)
    aligned = pd.read_parquet(paths.news_aligned)
    probs = pd.read_parquet(paths.emb_probs)
    emb = load_embeddings(resolve_emb_path(paths.emb_cls, emb_local_cache))
    meta = train_path.with_suffix(".meta.json")
    bar_label = json.loads(meta.read_text(encoding="utf-8")).get("bar_label", "unknown") if meta.exists() else "unknown"

    test_ohlcv: pd.DataFrame | None = None
    resolved_test_sym = train_sym.upper()
    if test_symbol and str(test_symbol).lower() != train_sym:
        t_sym = str(test_symbol).lower()
        test_path = paths.processed_ohlcv_for(t_sym)
        if not test_path.exists():
            raise FileNotFoundError(
                f"Falta el parquet procesado del activo de test '{test_symbol}': {test_path}. "
                f"Ejecute antes `python -m src.data.ohlcv_loader`."
            )
        test_ohlcv = pd.read_parquet(test_path)
        resolved_test_sym = t_sym.upper()
        log.info(
            "Bundle cruzado cargado: entrenamiento en %s (%d velas) y test OOS en %s (%d velas)",
            train_sym.upper(), len(ohlcv), resolved_test_sym, len(test_ohlcv),
        )

    return DataBundle(
        ohlcv=ohlcv,
        aligned=aligned,
        probs=probs,
        emb=emb,
        bar_label=bar_label,
        test_ohlcv=test_ohlcv,
        train_symbol=train_sym.upper(),
        test_symbol=resolved_test_sym,
    )
