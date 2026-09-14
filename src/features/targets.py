"""Targets de retorno logarítmico a 1 y 65 velas y su estandarización por pliegue."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

TARGET_COLUMNS = ["y1", "y65"]


def compute_targets(close: pd.Series, horizons: tuple[int, int] = (1, 65)) -> pd.DataFrame:
    """y_h(t) = ln(C_{t+h} / C_t) sobre el índice posicional de la rejilla. NaN al final."""
    log_close = np.log(close.astype(float))
    out = pd.DataFrame(index=close.index)
    for h in horizons:
        out[f"y{h}"] = log_close.shift(-h) - log_close
    return out


@dataclass
class TargetScaler:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, y: np.ndarray) -> "TargetScaler":
        y = np.asarray(y, dtype=float)
        std = np.nanstd(y, axis=0)
        return cls(mean=np.nanmean(y, axis=0), std=np.where(std > 1e-12, std, 1.0))

    def transform(self, y: np.ndarray) -> np.ndarray:
        return (np.asarray(y, dtype=float) - self.mean) / self.std

    def inverse(self, y_std: np.ndarray) -> np.ndarray:
        return np.asarray(y_std, dtype=float) * self.std + self.mean

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"mean": self.mean.tolist(), "std": self.std.tolist()}), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "TargetScaler":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(mean=np.asarray(data["mean"], dtype=float), std=np.asarray(data["std"], dtype=float))
