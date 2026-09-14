"""Purged walk-forward con embargo (Sección 8.1 de la spec; López de Prado, cap. 7).

Una muestra en t tiene etiqueta que abarca [t, t + H]. Para que ninguna
etiqueta de entrenamiento toque el bloque de test que empieza en `test_start`:
- purga: se eliminan las muestras con t + H >= test_start;
- embargo: se añade un margen adicional de H velas.
Equivale a train_end = test_start - 2H (exclusivo). La validación interna es
el último `val_frac` de [0, train_end) con purga de H entre entrenamiento y
validación. Los índices son posiciones en la rejilla de velas.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FoldSplit:
    fold: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    horizon: int

    @property
    def train_end(self) -> int:
        return int(self.test_idx[0]) - 2 * self.horizon


def purged_walk_forward(n_samples: int, test_start_idx: int, n_folds: int, horizon: int, val_frac: float = 0.1) -> list[FoldSplit]:
    """Generador de k pliegues walk-forward purgados con embargo.

    Divide [test_start_idx, n_samples) en n_folds bloques disjuntos de test con
    entrenamiento expansivo [0, train_end) donde train_end = test_idx[0] - 2H.
    La validación interna es el último val_frac de [0, train_end) con purga de H.
    """
    if test_start_idx <= 4 * horizon:
        raise ValueError(f"Historia insuficiente antes del test: {test_start_idx} <= 4H = {4 * horizon}")
    if test_start_idx >= n_samples:
        raise ValueError("test_start_idx debe ser menor que n_samples")
    if not (0.0 <= val_frac < 1.0):
        raise ValueError(f"val_frac debe estar en [0.0, 1.0), recibido {val_frac}")
    if n_folds < 1:
        raise ValueError(f"n_folds debe ser >= 1, recibido {n_folds}")

    edges = np.linspace(test_start_idx, n_samples, n_folds + 1).astype(int)
    folds: list[FoldSplit] = []
    for k in range(n_folds):
        test_idx = np.arange(edges[k], edges[k + 1])
        train_end = int(edges[k]) - 2 * horizon
        n_val = int(round(train_end * val_frac))
        val_start = train_end - n_val
        train_idx = np.arange(0, max(val_start - horizon, 0))
        val_idx = np.arange(val_start, train_end)

        # Validación post-hoc: asegurar que train e índices de validación no están vacíos cuando sea necesario
        if len(train_idx) == 0:
            raise ValueError(f"Pliegue {k}: train_idx vacío (train_end={train_end}, horizon={horizon})")
        if val_frac > 0 and len(val_idx) == 0:
            raise ValueError(f"Pliegue {k}: val_idx vacío con val_frac={val_frac} (train_end={train_end})")

        folds.append(FoldSplit(fold=k, train_idx=train_idx, val_idx=val_idx, test_idx=test_idx, horizon=horizon))
    return folds


def first_index_at_or_after(ts: pd.Series, date: str) -> int:
    """Posición de la primera vela con ts_close >= date (interpretada en la zona horaria de ts)."""
    target = pd.Timestamp(date, tz=str(ts.dt.tz)) if ts.dt.tz is not None else pd.Timestamp(date)
    hits = np.flatnonzero((ts >= target).to_numpy())
    if len(hits) == 0:
        raise ValueError(f"Ninguna vela en o después de {date}")
    return int(hits[0])
