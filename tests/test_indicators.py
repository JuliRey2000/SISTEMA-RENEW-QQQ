"""Tests de indicadores: sin mirada al futuro, columnas, gap y calendario."""
import numpy as np
import pandas as pd

from src.features.indicators import CALENDAR_COLUMNS, INDICATOR_COLUMNS, compute_indicators


def test_no_lookahead_row_t_equals_truncated_computation(synthetic_ohlcv):
    full = compute_indicators(synthetic_ohlcv)
    for t in (100, 400, 777):
        partial = compute_indicators(synthetic_ohlcv.iloc[: t + 1])
        pd.testing.assert_series_equal(full.iloc[t], partial.iloc[t], check_names=False)


def test_columns_and_warmup(synthetic_ohlcv):
    out = compute_indicators(synthetic_ohlcv)
    assert list(out.columns) == INDICATOR_COLUMNS
    assert set(CALENDAR_COLUMNS) <= set(INDICATOR_COLUMNS)
    assert not out.iloc[200:].isna().any().any()
    expected_ret = np.log(synthetic_ohlcv["close"]).diff()
    pd.testing.assert_series_equal(out["ret_1"], expected_ret, check_names=False)


def test_overnight_gap_only_on_first_bar(synthetic_ohlcv):
    out = compute_indicators(synthetic_ohlcv)
    later = synthetic_ohlcv["bar_in_session"] > 0
    assert (out.loc[later, "overnight_gap"] == 0.0).all()
    first = (synthetic_ohlcv["bar_in_session"] == 0) & (synthetic_ohlcv.index > 0)
    assert (out.loc[first, "overnight_gap"] != 0.0).any()


def test_calendar_features(synthetic_ohlcv):
    out = compute_indicators(synthetic_ohlcv)
    assert out[["tod_sin", "tod_cos", "dow_sin", "dow_cos"]].abs().max().max() <= 1.0
    regular_first = (synthetic_ohlcv["bar_in_session"] == 0) & (synthetic_ohlcv["bars_in_session"] == 13)
    assert (out.loc[regular_first, "bars_to_close"] == 12).all()
