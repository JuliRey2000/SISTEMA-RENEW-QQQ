"""Tests de la validación walk-forward purgada: cronología, purga, embargo y validación interna."""
import numpy as np
import pandas as pd
import pytest

from src.evaluation.purged_cv import first_index_at_or_after, purged_walk_forward


def test_five_folds_respect_purge_and_embargo():
    H = 65
    folds = purged_walk_forward(n_samples=10_000, test_start_idx=6_000, n_folds=5, horizon=H, val_frac=0.1)
    assert len(folds) == 5
    assert folds[0].test_idx[0] == 6_000 and folds[-1].test_idx[-1] == 9_999
    for k, f in enumerate(folds):
        assert f.fold == k
        assert len(f.test_idx) == 800
        assert f.train_idx.max() + 2 * H < f.test_idx.min()
        assert f.val_idx.max() + H < f.test_idx.min()
        assert f.train_idx.max() + H < f.val_idx.min()
        assert f.train_end == f.test_idx[0] - 2 * H
        assert set(f.train_idx).isdisjoint(f.val_idx) and set(f.val_idx).isdisjoint(f.test_idx)
        assert 0.09 < len(f.val_idx) / f.train_end < 0.11
    for prev, nxt in zip(folds, folds[1:]):
        assert prev.test_idx[-1] + 1 == nxt.test_idx[0]
        assert len(nxt.train_idx) > len(prev.train_idx)  # ventana expansiva


def test_rejects_too_small_history():
    with pytest.raises(ValueError):
        purged_walk_forward(n_samples=1000, test_start_idx=100, n_folds=5, horizon=65)


def test_first_index_at_or_after():
    ts = pd.Series(pd.date_range("2021-01-04 10:00", periods=40, freq="30min", tz="America/New_York"))
    assert first_index_at_or_after(ts, "2021-01-04") == 0
    assert first_index_at_or_after(ts, "2021-01-04 11:00") == 2
    with pytest.raises(ValueError):
        first_index_at_or_after(ts, "2030-01-01")


def test_non_divisible_range_is_contiguous_and_complete():
    """Rango indivisible: bloques de test contiguos, no solapados, último termina en n_samples-1."""
    H = 65
    folds = purged_walk_forward(n_samples=10_003, test_start_idx=6_000, n_folds=5, horizon=H)

    # Verificar que test_idx es contiguos, no solapados, y cubre [6_000, 10_003)
    all_test = np.concatenate([f.test_idx for f in folds])
    assert np.array_equal(all_test, np.arange(6_000, 10_003)), "test_idx no es contiguos o incompleto"

    # El último índice debe ser n_samples - 1
    assert folds[-1].test_idx[-1] == 10_002, "Último pliegue no termina en n_samples-1"

    # Verificar que embargo y purga se mantienen
    for f in folds:
        assert f.train_idx.max() + 2 * H < f.test_idx.min(), f"Embargo fallido en pliegue {f.fold}"


def test_single_fold_without_validation_and_zero_horizon():
    """Casos extremos: sin validación (val_frac=0), un único pliegue, horizonte cero."""
    # (a) Un pliegue, sin validación, horizon=65
    H = 65
    folds_a = purged_walk_forward(n_samples=2_000, test_start_idx=1_000, n_folds=1, horizon=H, val_frac=0.0)
    assert len(folds_a) == 1
    f_a = folds_a[0]
    assert len(f_a.val_idx) == 0, "val_idx no debe estar vacío con val_frac=0.0"
    assert f_a.train_idx.max() + 2 * H < f_a.test_idx.min(), "Embargo fallido"
    assert f_a.train_end == 870, f"train_end={f_a.train_end}, esperado 870"
    assert f_a.test_idx[-1] == 1_999, f"test_idx[-1]={f_a.test_idx[-1]}, esperado 1_999"

    # (b) Dos pliegues, horizon=0
    folds_b = purged_walk_forward(n_samples=2_000, test_start_idx=1_000, n_folds=2, horizon=0)
    for f in folds_b:
        assert f.train_end == f.test_idx[0], f"train_end={f.train_end} != test_idx[0]={f.test_idx[0]} con horizon=0"
        assert f.train_idx.max() < f.test_idx[0], "train_idx.max() >= test_idx[0]"


def test_rejects_empty_train_when_val_frac_too_large():
    """Rechazar val_frac y n_folds inválidos; también la repro del revisor."""
    # Repro del revisor: val_frac demasiado grande causa train_idx vacío
    with pytest.raises(ValueError, match="(vacío|val_frac)"):
        purged_walk_forward(n_samples=1000, test_start_idx=300, n_folds=1, horizon=65, val_frac=0.9)

    # val_frac = 1.0 (fuera de rango)
    with pytest.raises(ValueError, match="val_frac"):
        purged_walk_forward(n_samples=1000, test_start_idx=400, n_folds=1, horizon=65, val_frac=1.0)

    # n_folds = 0 (inválido)
    with pytest.raises(ValueError, match="n_folds"):
        purged_walk_forward(n_samples=1000, test_start_idx=400, n_folds=0, horizon=65)
