"""Test del bucle de entrenamiento en CPU con datos diminutos: checkpoint, historial y métricas registradas."""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.features.dataset import HybridDataset, MixedBatchSampler, build_article_index
from src.features.targets import TargetScaler
from src.models.hybrid import HybridModel
from src.models.losses import UncertaintyWeightedHuber
from src.models.trainer import load_checkpoint, predict, train_one_fold


class TrainCfg:
    lr, weight_decay, max_epochs, warmup_epochs, patience, grad_clip, amp = 1e-3, 1e-4, 2, 0, 5, 1.0, False


def test_train_one_fold_saves_checkpoint_and_logs(tmp_path, grid_2021q1):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    ts = grid_2021q1["ts_close"].head(120)
    aligned = pd.DataFrame({
        "article_id": np.arange(10), "ts_utc": pd.to_datetime(["2021-01-04 12:00"] * 10, utc=True),
        "ts_close": [ts.iloc[i] for i in range(20, 30)], "segment": ["in"] * 10, "time_known": [1] * 10,
    })
    art_idx, art_known = build_article_index(aligned, ts, k_in=2, k_off=2)
    emb = rng.normal(size=(10, 16)).astype(np.float16)
    x = rng.normal(size=(120, 4)).astype(np.float32)
    y = rng.normal(size=(120, 2)).astype(np.float32)
    train_pos, val_pos = np.arange(10, 70), np.arange(80, 110)
    train_ds = HybridDataset(x, y, train_pos, art_idx, art_known, emb, lookback=8, text_window=3)
    val_ds = HybridDataset(x, y, val_pos, art_idx, art_known, emb, lookback=8, text_window=3)
    sampler = MixedBatchSampler(len(train_pos), 0, batch_size=16, rho=0.0, seed=0)
    train_loader = DataLoader(train_ds, batch_sampler=sampler)
    val_loader = DataLoader(val_ds, batch_size=16)
    model = HybridModel(n_vars=4, d_model=8, n_heads=2, dropout=0.0, d_emb=16, text_window=3, d_att_text=8)
    criterion = UncertaintyWeightedHuber()
    logged = []
    ckpt = tmp_path / "model_best.pt"
    history = train_one_fold(model, criterion, train_loader, val_loader, sampler, TrainCfg, "cpu", ckpt, lambda n, v, s: logged.append((n, v, s)), TargetScaler.fit(y))
    assert len(history) == 2 and ckpt.exists()
    names = {n for n, _, _ in logged}
    assert {"train/loss_total", "val/huber_h1", "val/huber_h65", "val/ic_h1", "val/ic_h65", "text_gate_mean", "uw_s_h1", "uw_s_h65", "lr"} <= names
    out = predict(model, val_loader, "cpu")
    assert out["pred"].shape == (30, 2) and out["y"].shape == (30, 2) and out["gate"].shape == (30,) and out["vsn"].shape == (4,)
    fresh = HybridModel(n_vars=4, d_model=8, n_heads=2, dropout=0.0, d_emb=16, text_window=3, d_att_text=8)
    info = load_checkpoint(fresh, UncertaintyWeightedHuber(), ckpt, "cpu")
    assert info["epoch"] in (0, 1)
    np.testing.assert_allclose(predict(fresh, val_loader, "cpu")["pred"], out["pred"], atol=1e-6)
