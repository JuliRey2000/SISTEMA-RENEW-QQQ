"""Métricas de regresión por horizonte (Sección 12 de la spec), en unidades desestandarizadas."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """Calcula métricas de regresión: MSE, MAE, R², IC (correlación de Spearman) y precisión direccional."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[mask], y_pred[mask]
    err = y_pred - y_true
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2)) if len(y_true) else 0.0
    ic = float(spearmanr(y_true, y_pred)[0]) if len(y_true) > 2 and np.std(y_pred) > 0 and np.std(y_true) > 0 else float("nan")
    return {
        "mse": float(np.mean(err**2)) if len(err) else float("nan"),
        "mae": float(np.mean(np.abs(err))) if len(err) else float("nan"),
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        "ic": ic,
        "diracc": float(np.mean(np.sign(y_true) == np.sign(y_pred))) if len(err) else float("nan"),
    }


def metrics_by_horizon(y_true, y_pred, names: tuple[str, ...] = ("h1", "h65")) -> dict[str, float]:
    """Calcula métricas de regresión por horizonte (columnas en y_true e y_pred)."""
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    out: dict[str, float] = {}
    for j, name in enumerate(names):
        for metric, value in regression_metrics(y_true[:, j], y_pred[:, j]).items():
            out[f"{metric}_{name}"] = value
    return out
