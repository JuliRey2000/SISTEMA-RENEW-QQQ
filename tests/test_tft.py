"""Tests del encoder TFT: formas, pesos VSN normalizados y causalidad."""
import torch

from src.models.tft import InterpretableMultiHeadAttention, TFTEncoder, VariableSelectionNetwork


def test_vsn_weights_sum_to_one():
    torch.manual_seed(0)
    vsn = VariableSelectionNetwork(n_vars=5, d_model=8, dropout=0.0)
    out, w = vsn(torch.randn(2, 7, 5))
    assert out.shape == (2, 7, 8) and w.shape == (2, 7, 5)
    torch.testing.assert_close(w.sum(-1), torch.ones(2, 7))


def test_attention_is_causal_with_mask():
    torch.manual_seed(0)
    attn = InterpretableMultiHeadAttention(d_model=8, n_heads=2, dropout=0.0)
    L = 6
    mask = torch.triu(torch.ones(L, L, dtype=torch.bool), diagonal=1)
    out, a = attn(torch.randn(1, L, 8), mask)
    assert out.shape == (1, L, 8) and a.shape == (1, 2, L, L)
    assert torch.all(a[..., 0, 1:] == 0)  # el primer paso solo se atiende a sí mismo


def test_encoder_is_causal_and_returns_weights():
    torch.manual_seed(0)
    enc = TFTEncoder(n_vars=4, d_model=8, n_heads=2, dropout=0.0).eval()
    x = torch.randn(3, 10, 4)
    H, w = enc(x)
    assert H.shape == (3, 10, 8) and w.shape == (3, 10, 4)
    x2 = x.clone()
    x2[:, 7:, :] += 5.0  # perturbar el futuro relativo a t = 6
    H2, _ = enc(x2)
    torch.testing.assert_close(H[:, :7], H2[:, :7])
    assert not torch.allclose(H[:, 7:], H2[:, 7:])
