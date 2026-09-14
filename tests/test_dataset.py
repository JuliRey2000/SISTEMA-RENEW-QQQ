"""Tests del índice de artículos, del dataset multimodal y del sampler con inyección."""
import numpy as np
import pandas as pd
import pytest
import torch

from src.features.dataset import (
    HybridDataset, MixedBatchSampler, SyntheticBank, build_article_index, compute_candle_mean_cls, valid_positions,
)


def make_aligned(ts):
    return pd.DataFrame({
        "article_id": [0, 1, 2, 3, 4],
        "ts_utc": pd.to_datetime(["2021-01-04 12:00", "2021-01-04 12:30", "2021-01-04 13:00", "2021-01-05 15:10", "2021-01-05 15:20"], utc=True),
        "ts_close": [ts.iloc[0], ts.iloc[0], ts.iloc[0], ts.iloc[14], ts.iloc[14]],
        "segment": ["off", "off", "off", "in", "in"],
        "time_known": [1, 0, 1, 1, 1],
    })


def test_build_article_index_keeps_most_recent(grid_2021q1):
    ts = grid_2021q1["ts_close"].head(60)
    art_idx, art_known = build_article_index(make_aligned(ts), ts, k_in=1, k_off=2)
    assert art_idx.shape == (60, 2, 2) and art_known.shape == (60, 2, 2)
    assert art_idx[0, 1].tolist() == [1, 2]  # los dos más recientes de tres artículos off
    assert art_known[0, 1].tolist() == [0.0, 1.0]
    assert art_idx[14, 0].tolist() == [4, -1]  # k_in = 1: solo el más reciente
    assert (art_idx[1:14] == -1).all()


def test_candle_mean_cls_and_valid_positions():
    emb = np.arange(5 * 3, dtype=np.float16).reshape(5, 3)
    art_idx = np.full((2, 2, 2), -1, dtype=np.int64)
    art_idx[0, 1] = [1, 2]
    mean = compute_candle_mean_cls(art_idx, emb)
    np.testing.assert_allclose(mean[0, 1], (emb[1].astype(float) + emb[2].astype(float)) / 2)
    assert (mean[1] == 0).all()
    X = np.ones((10, 2)); X[:3] = np.nan
    y = np.ones((10, 2)); y[-2:] = np.nan
    assert valid_positions(X, y, lookback=3).tolist() == [5, 6, 7]


def test_dataset_items_and_synthetic_injection(grid_2021q1):
    ts = grid_2021q1["ts_close"].head(60)
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(5, 6)).astype(np.float16)
    art_idx, art_known = build_article_index(make_aligned(ts), ts, k_in=1, k_off=2)
    x = rng.normal(size=(60, 3)).astype(np.float32)
    y = rng.normal(size=(60, 2)).astype(np.float32)
    positions = np.array([14, 20, 30])
    ds = HybridDataset(x, y, positions, art_idx, art_known, emb, lookback=10, text_window=4)
    item = ds[0]
    assert item["x_num"].shape == (10, 3) and item["text_emb"].shape == (4, 2, 2, 6)
    assert item["text_emb"].dtype == torch.float16 and item["text_mask"].dtype == torch.bool
    torch.testing.assert_close(item["x_num"], torch.from_numpy(x[5:15]))
    assert item["text_mask"][3, 0].tolist() == [True, False]  # vela 14, segmento in, 1 artículo
    torch.testing.assert_close(item["text_emb"][3, 0, 0].float(), torch.from_numpy(emb[4].astype(np.float32)))
    assert (item["text_emb"][3, 0, 1] == 0).all()
    assert bool(item["is_synthetic"]) is False

    bank = SyntheticBank(x_num=np.zeros((2, 10, 3), np.float32), y=np.ones((2, 2), np.float32), anchor_pos=np.array([14, 20]))
    ds_syn = HybridDataset(x, y, positions, art_idx, art_known, emb, lookback=10, text_window=4, synthetic=bank)
    assert len(ds_syn) == 5
    syn_item = ds_syn[3]
    assert bool(syn_item["is_synthetic"]) is True and (syn_item["x_num"] == 0).all()
    assert syn_item["text_mask"][3, 0].tolist() == [True, False]  # texto heredado del ancla 14


def test_mixed_batch_sampler_mixes_fixed_ratio():
    sampler = MixedBatchSampler(n_real=100, n_syn=20, batch_size=10, rho=0.2, seed=0)
    batches = list(iter(sampler))
    assert len(batches) == len(sampler) == 13
    reals = [i for b in batches for i in b if i < 100]
    assert sorted(reals) == list(range(100))
    for b in batches[:-1]:
        assert sum(i >= 100 for i in b) == 2 and len(b) == 10
    sampler.set_epoch(1)
    assert list(iter(sampler))[0] != batches[0]
    pure = MixedBatchSampler(n_real=25, n_syn=0, batch_size=10, rho=0.2, seed=0)
    assert [len(b) for b in pure] == [10, 10, 5]


def test_dataset_rejects_positions_without_full_window(grid_2021q1):
    ts = grid_2021q1["ts_close"].head(60)
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(5, 6)).astype(np.float16)
    art_idx, art_known = build_article_index(make_aligned(ts), ts, k_in=1, k_off=2)
    x = rng.normal(size=(60, 3)).astype(np.float32)
    y = rng.normal(size=(60, 2)).astype(np.float32)

    # Posición 8 requiere al menos 9 (min_pos = max(10, 4) - 1)
    with pytest.raises(ValueError, match="posición mínima"):
        HybridDataset(x, y, np.array([8]), art_idx, art_known, emb, lookback=10, text_window=4)

    # Posición 60 fuera de rango
    with pytest.raises(ValueError, match="posición máxima.*fuera de rango"):
        HybridDataset(x, y, np.array([60]), art_idx, art_known, emb, lookback=10, text_window=4)

    # Anclaje sintético con posición inválida
    with pytest.raises(ValueError, match="anclaje sintético mínimo"):
        bank = SyntheticBank(x_num=np.zeros((2, 10, 3), np.float32), y=np.ones((2, 2), np.float32), anchor_pos=np.array([5]))
        HybridDataset(x, y, np.array([14, 20, 30]), art_idx, art_known, emb, lookback=10, text_window=4, synthetic=bank)

    # Posición 9 debería funcionar
    ds = HybridDataset(x, y, np.array([9]), art_idx, art_known, emb, lookback=10, text_window=4)
    assert ds[0]["x_num"].shape == (10, 3)
