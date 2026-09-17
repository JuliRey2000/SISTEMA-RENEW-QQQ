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


def test_sin_mascara_causal_las_posiciones_intermedias_ven_texto_posterior():
    """R27: fija el comportamiento actual (sin máscara) para que cambiarlo sea deliberado.

    Se mapea cada token de texto a una vela: con `L` posiciones de consulta y un token
    por vela, el token `j` pertenece a la vela `j`. Para la consulta intermedia `i`, los
    tokens `j > i` son velas posteriores, es decir futuras respecto a `i`.
    """
    torch.manual_seed(0)
    fusion = TextTimeCrossAttention(d_model=8, n_heads=2).eval()
    L = 5
    H, T = torch.randn(2, L, 8), torch.randn(2, L, 8)
    F, _, _ = fusion(H, T)

    # 1) No hay máscara: perturbar los tokens de velas posteriores a la posición 2 cambia
    #    la salida de esa posición intermedia.
    T_futuro = T.clone()
    T_futuro[:, 3:] += 5.0
    F_futuro, _, _ = fusion(H, T_futuro)
    assert not torch.allclose(F_futuro[:, 2], F[:, 2], atol=1e-6), "la posición intermedia debería ver el texto posterior"

    # 2) La última posición no depende de nada futuro: por un lado no queda ninguna vela
    #    posterior a la suya entre los tokens de texto (cubren [t-M+1, t]); por otro, su
    #    salida depende solo de H en esa misma posición, no del resto de la ventana.
    H_otras = H.clone()
    H_otras[:, :-1] += 5.0
    F_otras, g_otras, _ = fusion(H_otras, T)
    torch.testing.assert_close(F_otras[:, -1], F[:, -1])
    _, g, _ = fusion(H, T)
    torch.testing.assert_close(g_otras[:, -1], g[:, -1])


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
