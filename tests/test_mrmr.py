"""Tests de mRMR: selecciona features relevantes e independientes, descarta la copia redundante."""
import numpy as np
import pandas as pd

from src.features.mrmr import mrmr_select


def make_data(seed=0, n=600):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x3 = rng.normal(size=n)
    X = pd.DataFrame({
        "x1": x1,
        "x2": x1 + 0.1 * rng.normal(size=n),  # copia ruidosa de x1: redundante y algo menos relevante
        "x3": x3,
        "x4": rng.normal(size=n),
        "x5": rng.normal(size=n),
    })
    y = 2.0 * x1 + 1.5 * x3 + 0.5 * rng.normal(size=n)
    return X, y


def test_selects_relevant_independent_features_and_skips_duplicate():
    X, y = make_data()
    selected = mrmr_select(X, y, k=2)
    assert selected[0] == "x1"
    assert set(selected) == {"x1", "x3"}


def test_always_include_comes_first_and_counts_extra():
    X, y = make_data()
    selected = mrmr_select(X, y, k=2, always_include=["x5", "no_existe"])
    assert selected[0] == "x5" and len(selected) == 3
    assert "x2" not in selected


def test_two_targets_use_max_relevance():
    X, y = make_data()
    y2 = np.stack([y, X["x4"].to_numpy() + 0.1 * np.random.default_rng(1).normal(size=len(y))], axis=1)
    selected = mrmr_select(X, y2, k=3)
    # x4 entra por máxima relevancia sobre los targets
    assert "x4" in selected and "x3" in selected
    assert ("x1" in selected) != ("x2" in selected)  # x1 y x2 son casi intercambiables: entra exactamente una
    assert len(selected) == 3


def test_handles_nan_rows_and_constant_columns():
    X, y = make_data()
    X["const"] = 1.0
    X.loc[0, "x1"] = np.nan
    selected = mrmr_select(X, y, k=2)
    assert set(selected) == {"x1", "x3"}


def test_feature_perfectamente_correlacionada_encabeza_el_ranking():
    # R33: el estadístico F de una copia exacta del target es infinito; con posinf=0.0
    # acababa con relevancia cero, es decir la última del ranking en vez de la primera.
    X, y = make_data()
    X["copia_exacta"] = y
    selected = mrmr_select(X, y, k=1)
    assert selected == ["copia_exacta"]
    # también con dos targets: entra por la máxima relevancia sobre ambos
    ruido = 0.1 * np.random.default_rng(1).normal(size=len(y))
    y2 = np.stack([y, X["x4"].to_numpy() + ruido], axis=1)
    assert mrmr_select(X, y2, k=1) == ["copia_exacta"]
