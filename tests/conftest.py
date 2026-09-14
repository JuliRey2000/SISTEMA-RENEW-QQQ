"""Fixtures compartidas: rejilla RTH pequeña y OHLCV sintético con su esquema."""
import pandas as pd
import pytest

from src.data.calendar import build_rth_grid
from src.data.synthetic import make_synthetic_ohlcv


@pytest.fixture(scope="session")
def grid_2021q1() -> pd.DataFrame:
    return build_rth_grid("2021-01-04", "2021-03-31")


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
