"""Tests de normalización OHLCV: etiqueta de vela, imputación y descarte fuera de rejilla."""
import json
import numpy as np
import pandas as pd
import pytest

from src.data.ohlcv_loader import build_processed, detect_bar_label, main as ohlcv_main, normalize_ohlcv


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
    ts_1m_end = pd.Series(pd.date_range("2021-01-04 09:31", periods=10, freq="1min"))
    assert detect_bar_label(ts_1m_end) == "end"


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


def test_ohlcv_loader_av_1m_source_writes_meta(tmp_path, grid_2021q1):
    raw_av_30m_from_1m = tmp_path / "raw" / "av" / "qqq_30min_from_1m"
    raw_av_30m_from_1m.mkdir(parents=True)
    grid = grid_2021q1.head(26)
    make_raw(grid, "end").to_parquet(raw_av_30m_from_1m / "2021-01.parquet", index=False)

    df = ohlcv_main([
        "--config", "configs/default.yaml",
        "--source", "av_1m",
        f"data.root={tmp_path.as_posix()}",
        "data.start=2021-01-04",
        "data.end=2021-01-05",
    ])
    assert len(df) == 26
    meta_path = tmp_path / "processed" / "qqq_30min.meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta == {"bar_label": "end", "provider": "alphavantage", "source": "av_1m"}


def test_build_processed_fails_on_missing_months_when_complete_is_required(tmp_path):
    """Una descarga interrumpida no puede acabar en meses enteros de velas planas imputadas."""
    import pytest

    from src.data.calendar import build_rth_grid
    from src.data.ohlcv_loader import build_processed

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    grid = build_rth_grid("2021-01-04", "2021-01-29", 30)
    ts_start = (grid["ts_close"] - pd.Timedelta(minutes=30)).dt.tz_localize(None)
    month = pd.DataFrame({"timestamp": ts_start, "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 10})
    month.to_parquet(raw_dir / "2021-01.parquet", index=False)

    out = tmp_path / "processed" / "qqq_30min.parquet"
    with pytest.raises(RuntimeError, match="Faltan 2 meses"):
        build_processed(raw_dir, out, "2021-01-04", "2021-03-31", require_complete=True)
    assert not out.exists()

    # Mes presente pero con una sesión entera sin velas: también se rechaza
    holed = month[month["timestamp"].dt.day != 15]
    holed.to_parquet(raw_dir / "2021-01.parquet", index=False)
    with pytest.raises(RuntimeError, match="sin ninguna vela real"):
        build_processed(raw_dir, out, "2021-01-04", "2021-01-29", require_complete=True)

    # Sin la exigencia (Databento, --allow-missing) se conserva el comportamiento anterior
    df = build_processed(raw_dir, out, "2021-01-04", "2021-03-31")
    assert out.exists() and bool(df["imputed"].any())
