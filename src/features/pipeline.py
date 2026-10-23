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


def prepare_test_asset_fold(
    frame_train: FeatureFrame,
    test_ohlcv: pd.DataFrame,
    bundle: DataBundle,
    fold: FoldSplit,
    fold_data: FoldData,
    cfg: Config,
    ffd_d: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Prepara las matrices `(x_test_scaled, y_test_std, test_pos)` sobre el activo de test (p. ej. QQQ).

    Garantía anti-lookahead y de escala:
    1. Todos los estimadores (`ffd_d`, `feature_scaler`, `mrmr_select`, `target_scaler`) provienen
       exclusivamente del tramo de entrenamiento del activo primario (NQ) en `fold_data`.
    2. Para que `ffd_logclose` no sufra un desplazamiento de escala por la diferencia de nivel nominal
       entre NQ (~15 000) y QQQ (~375), los precios de QQQ se multiplican por la razón fija
       `R_k = close_NQ[anchor] / close_QQQ[anchor]` medida en `anchor = fold.train_end - 1`
       (estrictamente antes de la purga/embargo de `2H` barras y del inicio del test).
    3. Multiplicar OHLC por la constante `R_k` deja idénticos todos los retornos (`y1`, `y65`,
       `ret_1..13`) y todos los indicadores relativos (`rsi`, `macd_diff`, `bb`, `atr_14_rel`,
       `ema_ratio`, `hl_range`, `vwap_dev`, `overnight_gap`), al tiempo que alinea el nivel de
       `log(close)` con el del escalador de entrenamiento sin usar ningún dato futuro.
    4. Si `test_ohlcv` empieza después que `frame_train.grid` (p. ej. XNAS.ITCH en 2018-05 vs 2015-01),
       el tramo previo a la primera barra de QQQ (que queda años antes de `test_start`) se rellena
       hacia atrás con NQ escalado al primer precio de QQQ para que la ventana de convolución FFD
       esté completa desde la primera sesión de QQQ.
    """
    price_cols = ["open", "high", "low", "close"]
    grid_full = frame_train.grid[["ts_close", "session_date", "bar_in_session", "bars_in_session"]].copy()
    nq_ohlcv = bundle.ohlcv.reset_index(drop=True)

    t_df = test_ohlcv[["ts_close", *price_cols, "volume", "imputed"]].drop_duplicates("ts_close")
    merged = grid_full.merge(t_df, on="ts_close", how="left")

    valid_qqq = np.flatnonzero(merged["close"].notna().to_numpy())
    if len(valid_qqq) == 0:
        raise ValueError("El activo de test no tiene ninguna vela coincidente con la rejilla RTH")

    first_idx = int(valid_qqq[0])
    if first_idx > 0:
        splice_ratio = float(merged["close"].iloc[first_idx]) / float(nq_ohlcv["close"].iloc[first_idx])
        for col in price_cols:
            merged.loc[: first_idx - 1, col] = nq_ohlcv.loc[: first_idx - 1, col].to_numpy(dtype=float) * splice_ratio
        merged.loc[: first_idx - 1, "volume"] = nq_ohlcv.loc[: first_idx - 1, "volume"].to_numpy(dtype="int64")
        merged.loc[: first_idx - 1, "imputed"] = False

    # Relleno causal hacia adelante por si hubiera algún hueco puntual posterior a first_idx
    merged["imputed"] = merged["close"].isna()
    merged["close"] = merged["close"].ffill()
    for col in ("open", "high", "low"):
        merged[col] = merged[col].fillna(merged["close"])
    merged["volume"] = merged["volume"].fillna(0).astype("int64")

    anchor = max(0, int(fold.train_end) - 1)
    ratio_k = float(nq_ohlcv["close"].iloc[anchor]) / float(merged["close"].iloc[anchor])
    for col in price_cols:
        merged[col] = merged[col].astype(float) * ratio_k

    test_bundle = DataBundle(
        ohlcv=merged,
        aligned=bundle.aligned,
        probs=bundle.probs,
        emb=bundle.emb,
        bar_label=bundle.bar_label,
    )
    test_frame = build_feature_frame(test_bundle, cfg, ffd_d=ffd_d)
    valid_test = valid_positions(
        test_frame.features.to_numpy(dtype=float),
        test_frame.targets.to_numpy(dtype=float),
        cfg.cv.lookback,
    )
    test_pos = np.intersect1d(fold.test_idx, valid_test)
    if len(test_pos) == 0:
        raise ValueError(f"Pliegue {fold.fold}: sin muestras válidas en el activo de test ({bundle.test_symbol})")

    all_cols = list(test_frame.features.columns)
    x_all = pd.DataFrame(
        fold_data.feature_scaler.transform(test_frame.features.to_numpy(dtype=float)),
        columns=all_cols,
    )
    x_test_scaled = x_all[fold_data.feature_names].to_numpy(dtype=np.float32)
    y_test_std = fold_data.target_scaler.transform(test_frame.targets.to_numpy(dtype=float)).astype(np.float32)
    return x_test_scaled, y_test_std, test_pos
