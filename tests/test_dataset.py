"""Tests del índice de artículos, del dataset multimodal (S=4 segmentos + pesos) y del sampler con inyección."""
import numpy as np
import pandas as pd
import pytest
import torch

from src.features.dataset import (
    SEGMENTS, HybridDataset, MixedBatchSampler, SyntheticBank, build_article_index, compute_candle_mean_cls, valid_positions,
)


def make_aligned(ts):
    return pd.DataFrame({
        "article_id": [0, 1, 2, 3, 4, 5],
        "ts_utc": pd.to_datetime([
            "2021-01-04 12:00",
            "2021-01-04 12:30",
            "2021-01-04 13:00",
            "2021-01-05 15:10",
            "2021-01-05 15:20",
            "2021-01-05 15:25",
        ], utc=True),
        "ts_close": [ts.iloc[0], ts.iloc[0], ts.iloc[0], ts.iloc[14], ts.iloc[14], ts.iloc[14]],
        "segment": ["company_off", "company_off", "company_off", "company_in", "company_in", "macro_in"],
        "time_known": [1, 0, 1, 1, 1, 1],
        "entity_weight": [0.10, 0.12, 0.08, 0.05, 0.15, 1.0],
    })


def test_build_article_index_keeps_most_recent(grid_2021q1):
    ts = grid_2021q1["ts_close"].head(60)
    k_cfg = {"company_in": 1, "company_off": 2, "macro_in": 1, "macro_off": 2}
    art_idx, art_known, art_weight = build_article_index(make_aligned(ts), ts, k_cfg)
    assert len(SEGMENTS) == 4
    assert art_idx.shape == (60, 4, 2) and art_known.shape == (60, 4, 2) and art_weight.shape == (60, 4, 2)
    assert art_idx[0, 1].tolist() == [1, 2]  # los dos más recientes de tres artículos company_off
    assert art_known[0, 1].tolist() == [0.0, 1.0]
    np.testing.assert_allclose(art_weight[0, 1], [0.12, 0.08], atol=1e-6)
    assert art_idx[14, 0].tolist() == [4, -1]  # k_company_in = 1: solo el más reciente
    assert abs(float(art_weight[14, 0, 0]) - 0.15) < 1e-6
    assert art_idx[14, 2].tolist() == [5, -1]  # macro_in
    assert abs(float(art_weight[14, 2, 0]) - 1.0) < 1e-6
    assert (art_idx[1:14] == -1).all()


def test_candle_mean_cls_and_valid_positions():
    emb = np.arange(6 * 3, dtype=np.float16).reshape(6, 3)
    art_idx = np.full((2, 4, 2), -1, dtype=np.int64)
    art_idx[0, 1] = [1, 2]
    art_idx[0, 2] = [5, -1]
    mean = compute_candle_mean_cls(art_idx, emb)
    assert mean.shape == (2, 4, 3)
    np.testing.assert_allclose(mean[0, 1], (emb[1].astype(float) + emb[2].astype(float)) / 2)
    np.testing.assert_allclose(mean[0, 2], emb[5].astype(float))
    assert (mean[1] == 0).all()
    X = np.ones((10, 2)); X[:3] = np.nan
    y = np.ones((10, 2)); y[-2:] = np.nan
    assert valid_positions(X, y, lookback=3).tolist() == [5, 6, 7]


def test_dataset_items_and_synthetic_injection(grid_2021q1):
    ts = grid_2021q1["ts_close"].head(60)
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(6, 6)).astype(np.float16)
    k_cfg = {"company_in": 1, "company_off": 2, "macro_in": 1, "macro_off": 2}
    art_idx, art_known, art_weight = build_article_index(make_aligned(ts), ts, k_cfg)
    x = rng.normal(size=(60, 3)).astype(np.float32)
    y = rng.normal(size=(60, 2)).astype(np.float32)
    positions = np.array([14, 20, 30])
    ds = HybridDataset(x, y, positions, art_idx, art_known, emb, lookback=10, text_window=4, art_weight=art_weight)
    item = ds[0]
    assert item["x_num"].shape == (10, 3) and item["text_emb"].shape == (4, 4, 2, 6)
    assert item["text_weight"].shape == (4, 4, 2) and item["text_weight"].dtype == torch.float32
    assert item["text_emb"].dtype == torch.float16 and item["text_mask"].dtype == torch.bool
    torch.testing.assert_close(item["x_num"], torch.from_numpy(x[5:15]))
    assert item["text_mask"][3, 0].tolist() == [True, False]  # vela 14, segmento company_in, 1 artículo
    torch.testing.assert_close(item["text_emb"][3, 0, 0].float(), torch.from_numpy(emb[4].astype(np.float32)))
    assert abs(float(item["text_weight"][3, 0, 0]) - 0.15) < 1e-6
    assert (item["text_emb"][3, 0, 1] == 0).all()
    assert bool(item["is_synthetic"]) is False

    bank = SyntheticBank(x_num=np.zeros((2, 10, 3), np.float32), y=np.ones((2, 2), np.float32), anchor_pos=np.array([14, 20]))
    ds_syn = HybridDataset(x, y, positions, art_idx, art_known, emb, lookback=10, text_window=4, synthetic=bank, art_weight=art_weight)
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
    emb = rng.normal(size=(6, 6)).astype(np.float16)
    art_idx, art_known, art_weight = build_article_index(make_aligned(ts), ts, k_in=1, k_off=2)
    x = rng.normal(size=(60, 3)).astype(np.float32)
    y = rng.normal(size=(60, 2)).astype(np.float32)

    # Posición 8 requiere al menos 9 (min_pos = max(10, 4) - 1)
    with pytest.raises(ValueError, match="posición mínima"):
        HybridDataset(x, y, np.array([8]), art_idx, art_known, emb, lookback=10, text_window=4, art_weight=art_weight)

    # Posición 60 fuera de rango
    with pytest.raises(ValueError, match="posición máxima.*fuera de rango"):
        HybridDataset(x, y, np.array([60]), art_idx, art_known, emb, lookback=10, text_window=4, art_weight=art_weight)

    # Anclaje sintético con posición inválida
    with pytest.raises(ValueError, match="anclaje sintético mínimo"):
        bank = SyntheticBank(x_num=np.zeros((2, 10, 3), np.float32), y=np.ones((2, 2), np.float32), anchor_pos=np.array([5]))
        HybridDataset(x, y, np.array([14, 20, 30]), art_idx, art_known, emb, lookback=10, text_window=4, synthetic=bank, art_weight=art_weight)

    # Posición 9 debería funcionar
    ds = HybridDataset(x, y, np.array([9]), art_idx, art_known, emb, lookback=10, text_window=4, art_weight=art_weight)
    assert ds[0]["x_num"].shape == (10, 3)


def test_top_k_ties_are_broken_by_weight_not_by_input_order():
    """Todos los artículos solo-fecha de un día comparten `ts_effective`: el orden de entrada no decide."""
    import pandas as pd

    from src.features.dataset import build_article_index

    ts_close = pd.Series(pd.to_datetime(["2021-03-02 10:00"]).tz_localize("America/New_York"))
    n = 12
    aligned = pd.DataFrame({
        "article_id": np.arange(n),
        "ts_close": [ts_close.iloc[0]] * n,
        "ts_effective": [pd.Timestamp("2021-03-01 23:59:59", tz="America/New_York")] * n,
        "segment": ["company_off"] * n,
        "time_known": [0] * n,
        # los 4 de mayor peso están al principio de la entrada (como AAPL/AMZN en el CSV de FNSPID)
        "entity_weight": [0.9, 0.8, 0.7, 0.6] + [0.01] * 8,
    })
    idx, _, weight = build_article_index(aligned, ts_close, {"company_in": 2, "company_off": 4, "macro_in": 2, "macro_off": 4})
    seg = 1  # company_off
    assert sorted(idx[0, seg].tolist()) == [0, 1, 2, 3]
    assert np.allclose(sorted(weight[0, seg].tolist()), [0.6, 0.7, 0.8, 0.9])

    # Misma selección con la entrada barajada o invertida
    for shuffled in (aligned.iloc[::-1], aligned.sample(frac=1.0, random_state=3)):
        idx2, _, _ = build_article_index(shuffled.reset_index(drop=True), ts_close, {"company_in": 2, "company_off": 4, "macro_in": 2, "macro_off": 4})
        assert sorted(idx2[0, seg].tolist()) == [0, 1, 2, 3]

    # Con pesos iguales la selección tampoco depende del orden de entrada
    flat = aligned.assign(entity_weight=1.0)
    picks = [
        sorted(build_article_index(df.reset_index(drop=True), ts_close, {"company_in": 2, "company_off": 4, "macro_in": 2, "macro_off": 4})[0][0, seg].tolist())
        for df in (flat, flat.iloc[::-1], flat.sample(frac=1.0, random_state=7))
    ]
    assert picks[0] == picks[1] == picks[2]
