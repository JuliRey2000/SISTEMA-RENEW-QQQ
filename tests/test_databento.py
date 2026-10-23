"""Tests de descarga OHLCV-1m de Databento, agregación a 30m RTH y transferencia cruzada NQ -> QQQ."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import data_paths, load_config
from src.data.databento import (
    COLUMNS_1M,
    DatabentoAssetSpec,
    download_asset_1m,
    group_contiguous_months_by_year,
    normalize_1m_df,
    resample_1m_to_30m,
    specs_from_config,
)
from src.data.ohlcv_loader import detect_bar_label
from src.data.synthetic import DataBundle, load_real_bundle, make_synthetic_bundle, make_synthetic_ohlcv
from src.evaluation.purged_cv import first_index_at_or_after, purged_walk_forward
from src.features.pipeline import build_feature_frame, prepare_fold, prepare_test_asset_fold


def _make_mock_1m_day(date_str: str = "2023-06-01", base_price: float = 15000.0) -> pd.DataFrame:
    """Crea barras de 1 min incluyendo premercado (09:00), RTH (09:30..15:59) y post-cierre (16:05)."""
    ts_ny = pd.date_range(f"{date_str} 09:00:00", f"{date_str} 16:15:00", freq="1min", tz="America/New_York")
    ts_utc = ts_ny.tz_convert("UTC")
    n = len(ts_utc)
    prices = base_price + np.arange(n, dtype=float)
    return pd.DataFrame(
        {
            "open": prices,
            "high": prices + 2.0,
            "low": prices - 1.0,
            "close": prices + 0.5,
            "volume": np.full(n, 10, dtype="int64"),
            "symbol": "NQ.v.0",
        },
        index=pd.DatetimeIndex(ts_utc, name="ts_event"),
    )


def test_specs_from_config_reads_nq_and_qqq():
    cfg = load_config("configs/default.yaml")
    specs = specs_from_config(cfg, "all")
    assert [s.name for s in specs] == ["nq", "qqq"]
    assert specs[0].dataset == "GLBX.MDP3" and specs[0].symbol == "NQ.v.0"
    assert specs[0].start == "2015-01-01" and specs[0].end == "2026-09-30"
    assert specs[1].dataset == "XNAS.ITCH" and specs[1].symbol == "QQQ"


def test_normalize_1m_df_handles_index_and_fixed_point():
    raw = _make_mock_1m_day("2023-06-01", base_price=15000.0)
    norm = normalize_1m_df(raw, default_symbol="NQ.v.0")
    assert list(norm.columns) == COLUMNS_1M
    assert norm["ts_event"].is_monotonic_increasing

    # Simulación de precios en punto fijo (nanodólares 1e-9)
    raw_fixed = raw.copy()
    for col in ("open", "high", "low", "close"):
        raw_fixed[col] = (raw_fixed[col] * 1e9).astype("int64")
    norm_fixed = normalize_1m_df(raw_fixed, default_symbol="NQ.v.0")
    np.testing.assert_allclose(norm_fixed["close"].to_numpy(), norm["close"].to_numpy())


def test_resample_1m_to_30m_filters_rth_and_labels_at_close():
    df_1m = normalize_1m_df(_make_mock_1m_day("2023-06-01", base_price=1000.0))
    # El crudo 1m conserva las 436 barras (incluyendo premercado 09:00..09:29 y post-cierre 16:00..16:15)
    assert len(df_1m) == 436

    df_30m = resample_1m_to_30m(df_1m, bar_minutes=30)
    # En RTH (09:30..15:59) hay exactamente 13 velas de 30 min, etiquetadas de 10:00 a 16:00
    assert len(df_30m) == 13
    assert df_30m["timestamp"].iloc[0] == pd.Timestamp("2023-06-01 10:00:00")
    assert df_30m["timestamp"].iloc[-1] == pd.Timestamp("2023-06-01 16:00:00")
    assert detect_bar_label(df_30m["timestamp"]) == "end"

    # La primera vela RTH (10:00) empieza en el minuto 09:30 (índice 30 desde las 09:00) y cierra en 09:59 (índice 59)
    assert df_30m["open"].iloc[0] == 1000.0 + 30.0
    assert df_30m["close"].iloc[0] == 1000.0 + 59.0 + 0.5
    assert df_30m["volume"].iloc[0] == 30 * 10


def test_group_contiguous_months_by_year():
    months = ["2022-11", "2022-12", "2023-01", "2023-02", "2023-04"]
    assert group_contiguous_months_by_year(months) == [
        ["2022-11", "2022-12"],
        ["2023-01", "2023-02"],
        ["2023-04"],
    ]


def test_download_asset_1m_caches_1m_and_30m_and_skips_cached(tmp_path):
    spec = DatabentoAssetSpec(
        name="nq", dataset="GLBX.MDP3", symbol="NQ.v.0",
        stype_in="continuous", schema="ohlcv-1m",
        start="2023-06-01", end="2023-07-31",
    )
    out_1m = tmp_path / "raw" / "nq_1m"
    out_30m = tmp_path / "raw" / "nq_30min"
    calls = []

    def fake_fetch(s, start_iso, end_iso):
        calls.append((start_iso, end_iso))
        return pd.concat([_make_mock_1m_day("2023-06-01"), _make_mock_1m_day("2023-07-03")])

    rep1 = download_asset_1m(spec, out_1m, out_30m, fetch_range=fake_fetch, get_cost=lambda *_: 0.25)
    assert rep1.completed == ["2023-06", "2023-07"]
    assert rep1.estimated_cost_usd == 0.25
    assert len(calls) == 1  # agrupado en una sola llamada anual para 2023
    assert (out_1m / "2023-06.parquet").exists()
    assert (out_30m / "2023-06.parquet").exists()

    # Si se borra un parquet de 30m pero existe el de 1m, lo regenera sin llamar a la red
    (out_30m / "2023-06.parquet").unlink()

    def must_not_call(*_args):
        raise AssertionError("No debe llamar a Databento cuando el parquet 1m ya existe")

    rep2 = download_asset_1m(spec, out_1m, out_30m, fetch_range=must_not_call)
    assert rep2.skipped == ["2023-06", "2023-07"]
    assert rep2.completed == []
    assert (out_30m / "2023-06.parquet").exists()


def test_prepare_test_asset_fold_eliminates_scale_jump_and_preserves_qqq_targets():
    """Entrenar en NQ (~15 000) y testear OOS en QQQ (~375) mantiene intactos los retornos de QQQ."""
    cfg = load_config("configs/smoke.yaml")
    bundle_nq = make_synthetic_bundle(
        cfg.data.synthetic_n_bars, cfg.data.synthetic_n_articles,
        cfg.data.synthetic_start, seed=42, d_emb=cfg.model.d_emb,
    )
    # Escalamos NQ al nivel de ~15 000 puntos del índice futuro
    for col in ("open", "high", "low", "close"):
        bundle_nq.ohlcv[col] = bundle_nq.ohlcv[col] * 50.0

    # Creamos una serie QQQ (~300 USD) que además empieza 300 barras más tarde (como XNAS.ITCH en 2018-05)
    qqq_full = make_synthetic_ohlcv(bundle_nq.ohlcv[["ts_close", "session_date", "bar_in_session", "bars_in_session"]], seed=99)
    qqq_partial = qqq_full.iloc[300:].reset_index(drop=True)
    bundle_nq.test_ohlcv = qqq_partial
    bundle_nq.train_symbol = "NQ"
    bundle_nq.test_symbol = "QQQ"

    ffd_d = 0.40
    frame_nq = build_feature_frame(bundle_nq, cfg, ffd_d=ffd_d)
    test_start = first_index_at_or_after(frame_nq.grid["ts_close"], cfg.cv.test_start)
    folds = purged_walk_forward(len(frame_nq.features), test_start, cfg.cv.n_folds, cfg.cv.horizon_long, cfg.cv.val_frac)
    fold0 = folds[0]
    fold_data = prepare_fold(frame_nq, fold0, cfg)

    x_test, y_test_std, test_pos = prepare_test_asset_fold(
        frame_nq, qqq_partial, bundle_nq, fold0, fold_data, cfg, ffd_d=ffd_d
    )
    assert len(test_pos) > 0
    assert not np.isnan(x_test[test_pos]).any()

    # Al desestandarizar y_test_std debemos recuperar exactamente los retornos logarítmicos de QQQ
    y_qqq_recovered = fold_data.target_scaler.inverse(y_test_std[test_pos])
    qqq_close_on_grid = qqq_full["close"].to_numpy(dtype=float)
    expected_y1 = np.log(qqq_close_on_grid[test_pos + 1] / qqq_close_on_grid[test_pos])
    expected_y65 = np.log(qqq_close_on_grid[test_pos + cfg.cv.horizon_long] / qqq_close_on_grid[test_pos])
    np.testing.assert_allclose(y_qqq_recovered[:, 0], expected_y1, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(y_qqq_recovered[:, 1], expected_y65, rtol=1e-5, atol=1e-6)


def test_load_real_bundle_loads_nq_train_and_qqq_test(tmp_path):
    cfg = load_config("configs/default.yaml", [f"data.root={tmp_path.as_posix()}"])
    paths = data_paths(cfg)
    (tmp_path / "processed").mkdir(parents=True)
    (tmp_path / "embeddings").mkdir(parents=True)
    ts = pd.date_range("2021-01-04 10:00", periods=4, freq="30min", tz="America/New_York")
    for sym, price in (("nq", 15000.0), ("qqq", 375.0)):
        pd.DataFrame({
            "ts_close": ts, "open": price, "high": price, "low": price, "close": price, "volume": 100,
            "session_date": ts.date, "bar_in_session": np.arange(4), "bars_in_session": 4, "imputed": False,
        }).to_parquet(paths.processed_ohlcv_for(sym), index=False)
    pd.DataFrame({
        "article_id": [0, 1], "ts_utc": ts[:2].tz_convert("UTC"), "ts_close": ts[1:3],
        "segment": ["in", "in"], "time_known": [1, 1],
    }).to_parquet(paths.news_aligned, index=False)
    pd.DataFrame({"article_id": [0, 1], "p_pos": [0.5, 0.4], "p_neg": [0.2, 0.3], "p_neu": [0.3, 0.3]}).to_parquet(
        paths.emb_probs, index=False
    )
    np.save(paths.emb_cls, np.zeros((2, 4), dtype=np.float16))

    bundle = load_real_bundle(paths, train_symbol="NQ", test_symbol="QQQ")
    assert bundle.train_symbol == "NQ" and bundle.test_symbol == "QQQ"
    assert float(bundle.ohlcv["close"].iloc[0]) == 15000.0
    assert bundle.test_ohlcv is not None
    assert float(bundle.test_ohlcv["close"].iloc[0]) == 375.0
    del bundle


def test_detect_and_apply_causal_roll_adjustment_eliminates_roll_jump():
    """El ajuste causal por razón elimina el salto a las 00:00 UTC del roll y es idempotente."""
    from src.data.rolls import apply_causal_roll_adjustment, detect_quarterly_rolls

    ts = pd.date_range("2023-03-14 23:55:00", "2023-03-15 00:05:00", freq="1min", tz="UTC")
    n = len(ts)
    prices = np.where(np.arange(n) < 5, 10000.0, 10150.0)
    df = pd.DataFrame({
        "ts_event": ts,
        "open": prices,
        "high": prices + 5.0,
        "low": prices - 5.0,
        "close": prices,
        "volume": np.full(n, 50, dtype="int64"),
        "symbol": "NQ.v.0",
    })

    rolls = detect_quarterly_rolls(df)
    assert len(rolls) == 1
    assert rolls["ts_event"].iloc[0] == pd.Timestamp("2023-03-15 00:00:00+00:00")
    assert pytest.approx(rolls["step_ratio"].iloc[0]) == 1.015
    assert pytest.approx(rolls["roll_factor"].iloc[0]) == 1.0 / 1.015

    adj = apply_causal_roll_adjustment(df, rolls)
    assert pytest.approx(adj["open"].iloc[5]) == float(adj["close"].iloc[4])
    assert pytest.approx(adj["open_raw"].iloc[5]) == 10150.0
    adj2 = apply_causal_roll_adjustment(adj, detect_quarterly_rolls(adj))
    np.testing.assert_allclose(adj2["close"].to_numpy(), adj["close"].to_numpy())

