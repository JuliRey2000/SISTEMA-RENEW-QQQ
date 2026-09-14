"""Señal long/short por umbral sobre la predicción normalizada (Sección 12 de la spec).

signal = +1 si y_hat / sigma > tau, -1 si < -tau, 0 en otro caso. Para el
horizonte a H velas, la exposición en t es la media de las señales emitidas
en [t-H+1, t]: posiciones solapadas de igual tamaño.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def threshold_signal(pred, sigma: float, tau: float) -> np.ndarray:
    """Genera señal long/short por umbral: +1 si z > tau, -1 si z < -tau, 0 en otro caso.

    z = pred / sigma
    """
    z = np.asarray(pred, dtype=float) / float(sigma)
    return np.where(z > tau, 1.0, np.where(z < -tau, -1.0, 0.0))


def overlapping_exposure(signal, horizon: int) -> np.ndarray:
    """Calcula exposición como media móvil de la señal sobre el horizonte."""
    return pd.Series(np.asarray(signal, dtype=float)).rolling(horizon, min_periods=1).mean().to_numpy()
