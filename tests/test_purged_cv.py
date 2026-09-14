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
