"""Indicadores técnicos causales en pandas puro (Sección 7.3 de la spec).

Todo indicador en la vela t usa solo información hasta t inclusive. Las medias
exponenciales usan `adjust=False` (recursión causal); los rolling son causales
por construcción; el VWAP es acumulado dentro de la sesión. `bars_to_close` se
deriva de `bars_in_session`, conocido de antemano por el calendario.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CALENDAR_COLUMNS = ["tod_sin", "tod_cos", "dow_sin", "dow_cos", "bars_to_close"]
INDICATOR_COLUMNS = [
    "ret_1", "ret_2", "ret_4", "ret_13", "rvol_13", "rvol_65", "rsi_14", "macd_diff",
    "bb_pctb_20", "bb_width_20", "atr_14_rel", "ema_13_ratio", "ema_65_ratio", "volume_z_65",
    "hl_range", "vwap_dev", "overnight_gap", *CALENDAR_COLUMNS,
]


def compute_indicators(ohlcv: pd.DataFrame) -> pd.DataFrame:
    df = ohlcv
    close, high, low, open_ = df["close"].astype(float), df["high"].astype(float), df["low"].astype(float), df["open"].astype(float)
    volume = df["volume"].astype(float)
    out = pd.DataFrame(index=df.index)

    log_close = np.log(close)
    ret_1 = log_close.diff()
    out["ret_1"] = ret_1
    out["ret_2"] = log_close.diff(2)
    out["ret_4"] = log_close.diff(4)
    out["ret_13"] = log_close.diff(13)
    out["rvol_13"] = ret_1.rolling(13).std()
    out["rvol_65"] = ret_1.rolling(65).std()

    # RSI de Wilder: medias exponenciales con alpha = 1/14
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    # Casos especiales: avg_loss==0 → RSI=100; ambas==0 → RSI=50
    rsi_14 = np.where(
        avg_loss == 0.0,
        np.where(avg_gain == 0.0, 50.0, 100.0),
        100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    )
    out["rsi_14"] = rsi_14

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    out["macd_diff"] = (macd - macd.ewm(span=9, adjust=False).mean()) / close

    ma20 = close.rolling(20).mean()
    sd20 = close.rolling(20).std()
    out["bb_pctb_20"] = (close - (ma20 - 2.0 * sd20)) / (4.0 * sd20).replace(0.0, np.nan)
    out["bb_width_20"] = 4.0 * sd20 / ma20

    prev_close = close.shift(1)
    true_range = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    out["atr_14_rel"] = true_range.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / close

    out["ema_13_ratio"] = close / close.ewm(span=13, adjust=False).mean() - 1.0
    out["ema_65_ratio"] = close / close.ewm(span=65, adjust=False).mean() - 1.0
    out["volume_z_65"] = (volume - volume.rolling(65).mean()) / volume.rolling(65).std().replace(0.0, np.nan)
    out["hl_range"] = (high - low) / close

    typical = (high + low + close) / 3.0
    session = df["session_date"]
    vwap = (typical * volume).groupby(session).cumsum() / volume.groupby(session).cumsum().replace(0.0, np.nan)
    out["vwap_dev"] = close / vwap - 1.0

    first_bar = df["bar_in_session"] == 0
    out["overnight_gap"] = np.log(open_ / prev_close).where(first_bar, 0.0)

    bar = df["bar_in_session"].astype(float)
    bars_total = df["bars_in_session"].astype(float)
    out["tod_sin"] = np.sin(2.0 * np.pi * bar / 13.0)
    out["tod_cos"] = np.cos(2.0 * np.pi * bar / 13.0)
    dow = pd.to_datetime(df["session_date"]).dt.dayofweek.astype(float)
    out["dow_sin"] = np.sin(2.0 * np.pi * dow / 5.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * dow / 5.0)
    out["bars_to_close"] = bars_total - 1.0 - bar
    return out[INDICATOR_COLUMNS]
