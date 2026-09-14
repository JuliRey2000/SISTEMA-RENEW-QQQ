"""Construcción del marco de features y preparación por pliegue sin fuga (Secciones 7 y 8).

Por pliegue: el escalador de features y el `TargetScaler` se ajustan solo
con las filas de entrenamiento; mRMR se ajusta solo con entrenamiento; las
posiciones válidas exigen ventana completa sin NaN y targets definidos.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import Config
from src.data.synthetic import DataBundle
from src.evaluation.purged_cv import FoldSplit
from src.features.dataset import valid_positions
from src.features.fracdiff import frac_diff_ffd
from src.features.indicators import compute_indicators
from src.features.mrmr import mrmr_select
from src.features.news_features import compute_news_features
from src.features.targets import TargetScaler, compute_targets


@dataclass
class FeatureFrame:
    features: pd.DataFrame
    targets: pd.DataFrame
    grid: pd.DataFrame
    log_close: np.ndarray


def build_feature_frame(bundle: DataBundle, cfg: Config, ffd_d: float | None = None) -> FeatureFrame:
    ohlcv = bundle.ohlcv.reset_index(drop=True)
    features = compute_indicators(ohlcv)
    news = compute_news_features(bundle.aligned, bundle.probs, ohlcv["ts_close"], halflife=cfg.features.news_halflife)
    features = pd.concat([features, news], axis=1)
    log_close = np.log(ohlcv["close"].to_numpy(dtype=float))
    if ffd_d is not None:
        features["ffd_logclose"] = frac_diff_ffd(log_close, ffd_d, cfg.features.ffd_tau)
    targets = compute_targets(ohlcv["close"], horizons=(1, cfg.cv.horizon_long))
    grid = ohlcv[["ts_close", "session_date", "bar_in_session", "bars_in_session"]].copy()
    return FeatureFrame(features=features, targets=targets, grid=grid, log_close=log_close)


@dataclass
class FoldData:
    feature_names: list[str]
    x_scaled: np.ndarray
    y_std: np.ndarray
    train_pos: np.ndarray
    val_pos: np.ndarray
    test_pos: np.ndarray
    feature_scaler: StandardScaler
    target_scaler: TargetScaler
    ret_col: int
    ret_mean: float
    ret_std: float


def prepare_fold(frame: FeatureFrame, fold: FoldSplit, cfg: Config) -> FoldData:
    all_cols = list(frame.features.columns)
    valid = valid_positions(frame.features.to_numpy(dtype=float), frame.targets.to_numpy(dtype=float), cfg.cv.lookback)
    train_pos = np.intersect1d(fold.train_idx, valid)
    val_pos = np.intersect1d(fold.val_idx, valid)
    test_pos = np.intersect1d(fold.test_idx, valid)
    if len(train_pos) == 0 or len(val_pos) == 0 or len(test_pos) == 0:
        raise ValueError(f"Pliegue {fold.fold} sin muestras válidas en alguno de los conjuntos")

    scaler = StandardScaler().fit(frame.features.iloc[train_pos].to_numpy(dtype=float))
    x_all = pd.DataFrame(scaler.transform(frame.features.to_numpy(dtype=float)), columns=all_cols)
    always = [c for c in cfg.features.always_include if c in all_cols]
    selected = mrmr_select(x_all.iloc[train_pos], frame.targets.iloc[train_pos].to_numpy(dtype=float), cfg.features.mrmr_k, always)
    target_scaler = TargetScaler.fit(frame.targets.iloc[train_pos].to_numpy(dtype=float))
    y_std = target_scaler.transform(frame.targets.to_numpy(dtype=float)).astype(np.float32)
    ret_all = all_cols.index("ret_1")
    return FoldData(
        feature_names=selected,
        x_scaled=x_all[selected].to_numpy(dtype=np.float32),
        y_std=y_std,
        train_pos=train_pos, val_pos=val_pos, test_pos=test_pos,
        feature_scaler=scaler, target_scaler=target_scaler,
        ret_col=selected.index("ret_1"),
        ret_mean=float(scaler.mean_[ret_all]), ret_std=float(scaler.scale_[ret_all]),
    )
