"""Tests de la fusión: roles Q/K/V estrictos, compuerta en (0, 1) y cierre de la vía de texto."""
import torch

from src.models.fusion import TextTimeCrossAttention


def test_shapes_and_gate_range():
    torch.manual_seed(0)
    fusion = TextTimeCrossAttention(d_model=8, n_heads=2)
    H, T = torch.randn(2, 5, 8), torch.randn(2, 6, 8)
    F, g, attn = fusion(H, T)
    assert F.shape == (2, 5, 8) and g.shape == (2, 5, 8) and attn.shape == (2, 5, 6)
    assert torch.all(g > 0) and torch.all(g < 1)
    torch.testing.assert_close(attn.sum(-1), torch.ones(2, 5))


def test_text_is_only_keys_and_values():
    # permutar los tokens de texto no cambia la salida (K/V sin posición); permutar el tiempo sí (Q)
    torch.manual_seed(0)
    fusion = TextTimeCrossAttention(d_model=8, n_heads=2).eval()
    H, T = torch.randn(2, 5, 8), torch.randn(2, 6, 8)
    F, _, _ = fusion(H, T)
    F_perm_text, _, _ = fusion(H, T[:, torch.randperm(6)])
    torch.testing.assert_close(F, F_perm_text)
    perm = torch.tensor([4, 3, 2, 1, 0])
    F_perm_time, _, _ = fusion(H[:, perm], T)
    torch.testing.assert_close(F_perm_time, F[:, perm])


def test_closed_gate_reduces_to_layernorm_of_H():
    torch.manual_seed(0)
    fusion = TextTimeCrossAttention(d_model=8, n_heads=2).eval()
    with torch.no_grad():
        fusion.gate.bias.fill_(-30.0)
    H, T = torch.randn(2, 5, 8), torch.randn(2, 6, 8)
    F, g, _ = fusion(H, T)
    assert g.max() < 1e-6
    torch.testing.assert_close(F, fusion.norm(H), atol=1e-5, rtol=1e-5)
    F2, _, _ = fusion(H, T * 10)
    torch.testing.assert_close(F, F2, atol=1e-5, rtol=1e-5)
