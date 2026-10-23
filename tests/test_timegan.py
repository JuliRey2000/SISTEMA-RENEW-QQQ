"""Tests del TimeGAN: penalización de gradiente, entrenamiento corto, muestreo, condiciones con S=4 y targets."""
import numpy as np
import torch

from src.models.timegan import (
    GanConfig, TimeGAN, build_conditions, build_gan_sequences, discriminative_score, gradient_penalty,
    sample_sequences, targets_from_sequences, train_timegan, vol_bin_edges, vol_bins,
)

D_EMB, N_BINS, N_SEG = 4, 2, 4


def make_model():
    return TimeGAN(n_features=3, d_emb=D_EMB, n_vol_bins=N_BINS, d_cond_proj=4, d_z=4, hidden=4, d_noise=4, n_segments=N_SEG)


def test_gradient_penalty_is_finite_and_nonnegative():
    torch.manual_seed(0)
    model = make_model()
    z_real, z_fake = torch.randn(6, 8, 4), torch.randn(6, 8, 4)
    c = torch.randn(6, N_SEG * D_EMB + N_BINS)
    gp = gradient_penalty(model, z_real, z_fake, c)
    assert torch.isfinite(gp) and gp.item() >= 0.0
    gp.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_train_and_sample_shapes():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(16, 8, 3)).astype(np.float32)
    C = rng.normal(size=(16, N_SEG * D_EMB + N_BINS)).astype(np.float32)
    cfg = GanConfig(n_critic=1, lambda_gp=10.0, eta_supervised=1.0, eta_moment=0.1, epochs_ae=1, epochs_sup=1, epochs_joint=1, batch_size=8, lr=1e-3)
    model = make_model()
    history = train_timegan(model, X, C, cfg, device="cpu")
    assert set(history) == {"recon", "sup", "critic", "gen"} and all(len(v) == 1 for v in history.values())
    synth = sample_sequences(model, C[:5], seq_len=8, device="cpu")
    assert synth.shape == (5, 8, 3) and np.isfinite(synth).all()


def test_conditions_bins_and_sequences():
    vol = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    edges = vol_bin_edges(vol, n_bins=2)
    bins = vol_bins(vol, edges)
    assert bins.min() == 0 and bins.max() == 1 and bins[0] == 0 and bins[-1] == 1
    mean_cls = np.arange(10 * N_SEG * D_EMB, dtype=np.float32).reshape(10, N_SEG, D_EMB)
    cond = build_conditions(mean_cls, positions=np.array([1, 9]), bins=bins, n_bins=2)
    assert cond.shape == (2, N_SEG * D_EMB + 2)
    np.testing.assert_allclose(cond[0, :D_EMB], mean_cls[1, 0])
    np.testing.assert_allclose(cond[0, 3 * D_EMB : 4 * D_EMB], mean_cls[1, 3])
    assert cond[0, -2:].tolist() == [1.0, 0.0] and cond[1, -2:].tolist() == [0.0, 1.0]
    forced = build_conditions(mean_cls, np.array([1]), bins, 2, force_bin=1)
    assert forced[0, -2:].tolist() == [0.0, 1.0]
    x = np.arange(40, dtype=np.float32).reshape(20, 2)
    seqs = build_gan_sequences(x, positions=np.array([4, 5]), lookback=3, horizon=2)
    assert seqs.shape == (2, 5, 2)
    np.testing.assert_allclose(seqs[0, :, 0], x[2:7, 0])


def test_targets_from_sequences():
    seq = np.zeros((1, 6, 2), dtype=np.float32)
    seq[0, :, 1] = [0.0, 0.0, 0.0, 1.0, 2.0, 3.0]
    y = targets_from_sequences(seq, ret_col=1, ret_mean=0.5, ret_std=2.0, lookback=3, horizon=3)
    np.testing.assert_allclose(y[0], [2.5, 2.5 + 4.5 + 6.5])


def test_discriminative_score_in_unit_interval():
    rng = np.random.default_rng(0)
    real = rng.normal(size=(40, 6, 3)).astype(np.float32)
    synth = rng.normal(size=(40, 6, 3)).astype(np.float32)
    score = discriminative_score(real, synth, epochs=1)
    assert 0.0 <= score <= 1.0
