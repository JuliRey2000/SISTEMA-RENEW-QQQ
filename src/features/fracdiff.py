"""Diferenciación fraccional con ventana fija (FFD), López de Prado (2018), cap. 5.

Fundamento: el operador (1 - B)^d con B el operador de retardo se expande en
serie binomial con pesos
    w_0 = 1,   w_k = -w_{k-1} * (d - k + 1) / k.
Para d = 1 se obtiene la primera diferencia [1, -1]; para d = 0 la identidad.
Con 0 < d < 1 los pesos decaen como k^{-(1+d)}: la serie diferenciada retiene
memoria de largo plazo (a diferencia del retorno) pero puede ser estacionaria.
El método FFD trunca los pesos cuando |w_k| < tau y aplica la misma ventana a
toda la serie, evitando el sesgo de la ventana expansiva.

La búsqueda de d recorre una rejilla y elige el mínimo d cuyo test ADF rechaza
la raíz unitaria (p < umbral): el menor d preserva la mayor correlación con la
serie original, es decir, la mayor memoria.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller


# Mínimo de observaciones válidas para el test ADF
MIN_ADF_OBS = 20


def ffd_weights(d: float, tau: float = 1e-4, max_len: int = 10_000) -> np.ndarray:
    weights = [1.0]
    k = 1
    while k < max_len:
        w = -weights[-1] * (d - k + 1) / k
        if abs(w) < tau:
            break
        weights.append(w)
        k += 1
    return np.asarray(weights, dtype=float)


def frac_diff_ffd(x, d: float, tau: float = 1e-4) -> np.ndarray:
    """Aplica (1 - B)^d con ventana fija. NaN en las primeras len(w) - 1 posiciones."""
    x = np.asarray(x, dtype=float)
    w = ffd_weights(d, tau)
    width = len(w)
    out = np.full(len(x), np.nan)
    if width > len(x):
        return out
    windows = np.lib.stride_tricks.sliding_window_view(x, width)  # cada fila: x[i..i+width-1], antiguo primero
    out[width - 1:] = windows @ w[::-1]  # w[0] multiplica al valor más reciente
    return out


def adf_pvalue(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return float(adfuller(x, regression="c", autolag="AIC")[1])


@dataclass
class FFDSearchResult:
    d: float
    pvalue: float
    corr: float
    table: pd.DataFrame


def search_min_d(x, d_step: float = 0.05, tau: float = 1e-4, pvalue_threshold: float = 0.05) -> FFDSearchResult:
    """Recorre d en [0, 1] y devuelve el mínimo d con ADF p < umbral, más la tabla completa."""
    x = np.asarray(x, dtype=float)
    grid = np.round(np.arange(0.0, 1.0 + 1e-9, d_step), 4)
    rows: list[tuple[float, float, float]] = []
    chosen: tuple[float, float, float] | None = None
    for d in grid:
        y = frac_diff_ffd(x, float(d), tau)
        mask = ~np.isnan(y)
        # Si hay muy pocas observaciones, no evaluar ADF
        if mask.sum() < MIN_ADF_OBS:
            rows.append((float(d), float("nan"), float("nan")))
            continue
        pvalue = adf_pvalue(y[mask])
        corr = float(np.corrcoef(x[mask], y[mask])[0, 1]) if mask.sum() > 2 else float("nan")
        rows.append((float(d), pvalue, corr))
        if chosen is None and pvalue < pvalue_threshold:
            chosen = (float(d), pvalue, corr)
    table = pd.DataFrame(rows, columns=["d", "pvalue", "corr"])
    # Si no hay ningún d con p válido y chosen es None, la serie es demasiado corta
    if chosen is None and np.all(np.isnan(table["pvalue"])):
        raise ValueError("la serie es demasiado corta para evaluar ningún d de la rejilla")
    if chosen is None:
        chosen = rows[-1]
    return FFDSearchResult(d=chosen[0], pvalue=chosen[1], corr=chosen[2], table=table)
