"""Fixtures compartidas: rejilla RTH pequeña y OHLCV sintético con su esquema."""
import numpy as np
import pandas as pd
import pytest

from src.data.calendar import build_rth_grid


@pytest.fixture(scope="session")
def grid_2021q1() -> pd.DataFrame:
    return build_rth_grid("2021-01-04", "2021-03-31")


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


@pytest.fixture
def synthetic_ohlcv(grid_2021q1) -> pd.DataFrame:
    return make_synthetic_ohlcv(grid_2021q1)


@pytest.fixture(scope="session")
def grid_early_close() -> pd.DataFrame:
    """Rejilla 2023-11-20 a 2023-11-30 que contiene sesión con cierre anticipado (2023-11-24)."""
    return build_rth_grid("2023-11-20", "2023-11-30")


@pytest.fixture
def synthetic_ohlcv_early_close(grid_early_close) -> pd.DataFrame:
    """OHLCV sintético sobre rejilla con sesión de cierre anticipado (7 barras)."""
    return make_synthetic_ohlcv(grid_early_close, seed=1)
