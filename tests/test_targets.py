"""Tests de targets logarítmicos y del escalador."""
import numpy as np
import pandas as pd

from src.features.targets import TARGET_COLUMNS, TargetScaler, compute_targets


def test_targets_are_forward_log_returns():
    close = pd.Series(np.array([100.0, 101.0, 99.0, 102.0, 103.0] + [104.0] * 70))
    y = compute_targets(close, horizons=(1, 65))
    assert list(y.columns) == TARGET_COLUMNS
    assert abs(y["y1"].iloc[0] - np.log(101.0 / 100.0)) < 1e-12
    assert abs(y["y65"].iloc[0] - np.log(close.iloc[65] / 100.0)) < 1e-12
    assert y["y1"].isna().sum() == 1 and y["y65"].isna().sum() == 65


def test_target_scaler_roundtrip_and_json(tmp_path):
    y = np.array([[0.1, 1.0], [0.3, 3.0], [np.nan, 5.0], [0.5, 7.0]])
    scaler = TargetScaler.fit(y)
    np.testing.assert_allclose(scaler.mean, [0.3, 4.0])
    z = scaler.transform(y)
    np.testing.assert_allclose(np.nanmean(z, axis=0), [0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(scaler.inverse(z)[0], y[0])
    scaler.save(tmp_path / "s.json")
    loaded = TargetScaler.load(tmp_path / "s.json")
    np.testing.assert_allclose(loaded.std, scaler.std)
