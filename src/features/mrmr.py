"""Selección mRMR, variante FCQ (Zhao, Anand y Wang, 2019, Uber).

Relevancia: estadístico F de la regresión univariante de cada feature contra
el target (máximo sobre los targets cuando hay varios). Redundancia: media de
|corr(x_j, x_i)| con las features ya seleccionadas. En cada iteración se
elige la feature que maximiza el cociente relevancia / redundancia. Las
features `always_include` entran primero y cuentan para la redundancia pero
no para `k`.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.feature_selection import f_regression

# Una feature perfectamente correlacionada con el target tiene residuo cero, así que su
# estadístico F es infinito; en coma flotante `f_regression` devuelve o bien +-inf o bien un
# número enorme de signo negativo (cuando corr**2 sale ligeramente por encima de 1 y el
# denominador 1 - corr**2 se vuelve negativo). Con `posinf=0.0` esa feature acababa con
# relevancia cero, es decir la última del ranking justo cuando es la más relevante. Se
# sustituye por un centinela finito y grande: queda por encima de cualquier F real sin
# propagar infinitos al cociente relevancia / redundancia. El F es no negativo por
# construcción, así que un valor negativo solo puede venir de esa degeneración numérica.
F_STAT_SENTINEL = 1e12


def mrmr_select(X: pd.DataFrame, y: np.ndarray, k: int, always_include: Sequence[str] = ()) -> list[str]:
    cols = list(X.columns)
    Xv = X.to_numpy(dtype=float)
    Y = np.asarray(y, dtype=float)
    if Y.ndim == 1:
        Y = Y[:, None]
    mask = ~np.isnan(Xv).any(axis=1) & ~np.isnan(Y).any(axis=1)
    Xv, Y = Xv[mask], Y[mask]

    relevance = np.zeros(len(cols))
    for j in range(Y.shape[1]):
        with np.errstate(divide="ignore", invalid="ignore"):
            f_stat, _ = f_regression(Xv, Y[:, j])
        f_stat = np.nan_to_num(np.asarray(f_stat, dtype=float), nan=0.0, posinf=F_STAT_SENTINEL, neginf=F_STAT_SENTINEL)
        relevance = np.maximum(relevance, np.where(f_stat < 0.0, F_STAT_SENTINEL, f_stat))
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.nan_to_num(np.abs(np.corrcoef(Xv, rowvar=False)), nan=0.0)

    index = {c: i for i, c in enumerate(cols)}
    selected = [c for c in always_include if c in index]
    candidates = [c for c in cols if c not in selected]
    target_len = len(selected) + k
    while candidates and len(selected) < target_len:
        best, best_score = candidates[0], -np.inf
        for c in candidates:
            i = index[c]
            redundancy = float(np.mean([corr[i, index[s]] for s in selected])) if selected else 0.0
            score = relevance[i] / max(redundancy, 1e-6)
            if score > best_score:
                best, best_score = c, score
        selected.append(best)
        candidates.remove(best)
    return selected
