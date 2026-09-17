"""Tests de normalización OHLCV: etiqueta de vela, imputación y descarte fuera de rejilla."""
import numpy as np
import pandas as pd
import pytest

from src.data.ohlcv_loader import detect_bar_label, normalize_ohlcv


def make_raw(grid: pd.DataFrame, label: str) -> pd.DataFrame:
    ts = grid["ts_close"].dt.tz_localize(None)
    if label == "start":
        ts = ts - pd.Timedelta(minutes=30)
    n = len(grid)
    return pd.DataFrame({
        "timestamp": ts.to_numpy(),
        "open": np.linspace(100, 101, n), "high": np.linspace(101, 102, n),
        "low": np.linspace(99, 100, n), "close": np.linspace(100.5, 101.5, n),
        "volume": np.arange(n) + 1,
    })


def test_detect_bar_label():
    grid = pd.DataFrame({"ts_close": pd.date_range("2021-01-04 10:00", periods=13, freq="30min")})
    assert detect_bar_label(make_raw(grid, "end")["timestamp"]) == "end"
    assert detect_bar_label(make_raw(grid, "start")["timestamp"]) == "start"


def test_start_labeled_input_is_shifted_to_close(grid_2021q1):
    grid = grid_2021q1.head(26)
    out, label = normalize_ohlcv(make_raw(grid, "start"), grid, bar_label="auto")
    assert label == "start"
    assert out["ts_close"].equals(grid["ts_close"])
    assert not out["imputed"].any()
    assert out["close"].iloc[0] == 100.5


def test_missing_bar_is_imputed_with_previous_close(grid_2021q1):
    grid = grid_2021q1.head(26)
    raw = make_raw(grid, "end").drop(index=5).reset_index(drop=True)
    out, _ = normalize_ohlcv(raw, grid, bar_label="end")
    assert len(out) == 26
    assert bool(out["imputed"].iloc[5]) is True
    assert out["close"].iloc[5] == out["close"].iloc[4]
    assert out["open"].iloc[5] == out["close"].iloc[4]
    assert out["volume"].iloc[5] == 0
    assert out["imputed"].sum() == 1


def test_off_grid_rows_are_dropped(grid_2021q1):
    grid = grid_2021q1.head(13)
    raw = make_raw(grid, "end")
    extra = raw.iloc[[0]].copy()
    extra["timestamp"] = pd.Timestamp("2021-01-04 09:00:00")
    raw = pd.concat([extra, raw], ignore_index=True)
    out, _ = normalize_ohlcv(raw, grid, bar_label="end")
    assert len(out) == 13
    assert out["ts_close"].dt.strftime("%H:%M").iloc[0] == "10:00"


def test_bar_label_invalido_lanza_error(grid_2021q1):
    # R37: cualquier valor distinto de auto/start se comportaba como "end" en silencio
    grid = grid_2021q1.head(13)
    raw = make_raw(grid, "end")
    with pytest.raises(ValueError, match="bar_label debe ser uno de"):
        normalize_ohlcv(raw, grid, bar_label="END")
    with pytest.raises(ValueError, match="'close'"):
        normalize_ohlcv(raw, grid, bar_label="close")
    for valido in ("auto", "start", "end"):
        normalize_ohlcv(raw, grid, bar_label=valido)
