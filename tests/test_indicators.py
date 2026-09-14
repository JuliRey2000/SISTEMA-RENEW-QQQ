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


def test_rsi_14_saturates_on_up_move():
    """RSI_14 satura en 100 sin pérdidas; no NaN post-calentamiento en tendencia alcista pura."""
    from src.data.calendar import build_rth_grid
    from tests.conftest import make_synthetic_ohlcv

    # Construir rejilla pequeña y generar cierre estrictamente creciente
    grid = build_rth_grid("2021-01-04", "2021-01-15")
    df = make_synthetic_ohlcv(grid, seed=0)
    # Sobrescribir con tendencia determinista: close = 300 * exp(0.001 * arange)
    close_vals = 300.0 * np.exp(0.001 * np.arange(len(df)))
    df["close"] = close_vals
    df["open"] = close_vals * 0.999
    df["high"] = close_vals * 1.001
    df["low"] = close_vals * 0.998

    out = compute_indicators(df)
    # Después del calentamiento (fila 30+), RSI debe ser exactamente 100 sin NaN
    warmup_end = 30
    rsi_post_warmup = out.iloc[warmup_end:]["rsi_14"]
    assert not rsi_post_warmup.isna().any(), f"NaN encontrado en RSI post-calentamiento: {rsi_post_warmup[rsi_post_warmup.isna()]}"
    assert (rsi_post_warmup == 100.0).all(), f"RSI no satura en 100: {rsi_post_warmup.unique()}"


def test_early_close_session_calendar(synthetic_ohlcv_early_close):
    """Valida calendario y bars_to_close en sesión con cierre anticipado (7 barras)."""
    ohlcv = synthetic_ohlcv_early_close
    out = compute_indicators(ohlcv)

    # Validar sesión con cierre anticipado: 2023-11-24 debe tener 7 barras
    from datetime import date
    early_session = ohlcv[ohlcv["session_date"] == date(2023, 11, 24)]
    assert len(early_session) == 7, f"Sesión 2023-11-24 debe tener 7 barras, tiene {len(early_session)}"
    assert (early_session["bars_in_session"] == 7).all()

    # Primer bar: bars_to_close debe ser 6 (7 - 1 - 0)
    first_bar = out.loc[early_session.index[0]]
    assert first_bar["bars_to_close"] == 6.0, f"Primer bar: esperado bars_to_close=6, obtenido {first_bar['bars_to_close']}"

    # Último bar: bars_to_close debe ser 0 (7 - 1 - 6)
    last_bar = out.loc[early_session.index[-1]]
    assert last_bar["bars_to_close"] == 0.0, f"Último bar: esperado bars_to_close=0, obtenido {last_bar['bars_to_close']}"

    # Sesión regular en el mismo frame: primer bar debe tener bars_to_close=12
    regular_session = ohlcv[(ohlcv["session_date"] != "2023-11-24") & (ohlcv["bar_in_session"] == 0) & (ohlcv["bars_in_session"] == 13)].iloc[0]
    regular_out = out.loc[regular_session.name]
    assert regular_out["bars_to_close"] == 12.0, f"Sesión regular: esperado bars_to_close=12, obtenido {regular_out['bars_to_close']}"

    # Validar que tod_sin/tod_cos del primer bar del 7-bar session (bar 0) sean iguales
    # a los del primer bar de sesión regular (ambos son posición 0 en 13, que mapea a 2π*0/13 = 0)
    # Ambos deben tener tod_sin=0, tod_cos=1
    assert np.isclose(out.loc[early_session.index[0], "tod_sin"], 0.0), "Primera barra 7-bar: tod_sin debe ser ~0"
    assert np.isclose(out.loc[early_session.index[0], "tod_cos"], 1.0), "Primera barra 7-bar: tod_cos debe ser ~1"
    assert np.isclose(regular_out["tod_sin"], 0.0), "Primera barra regular: tod_sin debe ser ~0"
    assert np.isclose(regular_out["tod_cos"], 1.0), "Primera barra regular: tod_cos debe ser ~1"
