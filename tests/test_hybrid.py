"""Tests de cabezales, pérdida con Uncertainty Weighting y modelo híbrido end-to-end."""
import torch
from torch import nn

from src.config import load_config
from src.models.heads import MultiHorizonHeads
from src.models.hybrid import HybridModel, build_model, count_parameters
from src.models.losses import UncertaintyWeightedHuber


def test_heads_shape():
    heads = MultiHorizonHeads(d_model=8, n_horizons=2)
    assert heads(torch.randn(4, 8)).shape == (4, 2)


def test_uncertainty_weights_move_and_lambda_syn_scales():
    torch.manual_seed(0)
    crit = UncertaintyWeightedHuber(n_tasks=2, base_weights=(1.0, 1.0), delta=1.0, lambda_syn=0.3)
    pred, target = torch.randn(8, 2), torch.randn(8, 2)
    real = torch.zeros(8, dtype=torch.bool)
    total_real, task = crit(pred, target, real)
    total_syn, _ = crit(pred, target, ~real)
    assert task.shape == (2,) and not task.requires_grad
    torch.testing.assert_close(total_syn, total_real * 0.3)  # con s_h = 0 el escalado es exacto
    opt = torch.optim.SGD(crit.parameters(), lr=0.1)
    total_real.backward()
    opt.step()
    assert not torch.allclose(crit.log_vars, torch.zeros(2))


def test_hybrid_forward_backward():
    torch.manual_seed(0)
    model = HybridModel(n_vars=5, d_model=8, n_heads=2, dropout=0.0, d_emb=16, text_window=3, d_att_text=8)
    B, L, M, K = 2, 6, 3, 4
    out = model(
        x_num=torch.randn(B, L, 5),
        text_emb=torch.randn(B, M, 2, K, 16).half(),
        text_mask=torch.rand(B, M, 2, K) > 0.5,
        text_known=torch.ones(B, M, 2, K),
    )
    assert out["pred"].shape == (B, 2) and out["vsn_weights"].shape == (B, L, 5)
    assert 0.0 < float(out["gate_mean"]) < 1.0
    out["pred"].sum().backward()
    assert count_parameters(model) > 0
    # Verificar flujo de gradiente a través de todas las ramas
    for name, sub in (("tft", model.tft), ("text", model.text), ("fusion", model.fusion), ("heads", model.heads)):
        grads = [p.grad for p in sub.parameters() if p.grad is not None]
        assert grads, f"sin gradiente en {name}"
        assert all(torch.isfinite(g).all() for g in grads), f"gradiente no finito en {name}"


class _FusionRampa(nn.Module):
    """Fusión de prueba: la compuerta crece linealmente de 0 a 1 con la posición de consulta.

    Con L posiciones, la media global de la compuerta vale ~0.5 mientras que la de la
    última posición vale exactamente 1.0, así que las dos lecturas son distinguibles.
    """

    def forward(self, H: torch.Tensor, T: torch.Tensor):
        B, L, d = H.shape
        rampa = torch.linspace(0.0, 1.0, L).view(1, L, 1).expand(B, L, d).contiguous()
        return H, rampa, torch.zeros(B, L, T.shape[1])


def test_gate_reportado_sigue_a_la_ultima_posicion():
    # R26: solo fused[:, -1] llega a los cabezales, así que gate_mean y gate_sample deben
    # medir la compuerta de esa posición, no el promedio sobre las L posiciones de consulta.
    torch.manual_seed(0)
    model = HybridModel(n_vars=5, d_model=8, n_heads=2, dropout=0.0, d_emb=16, text_window=3, d_att_text=8)
    model.fusion = _FusionRampa()
    B, L, M, K = 2, 6, 3, 4
    out = model(
        x_num=torch.randn(B, L, 5),
        text_emb=torch.randn(B, M, 2, K, 16).half(),
        text_mask=torch.rand(B, M, 2, K) > 0.5,
        text_known=torch.ones(B, M, 2, K),
    )
    esperado_ultima = 1.0
    esperado_global = float(torch.linspace(0.0, 1.0, L).mean())
    assert abs(float(out["gate_mean"]) - esperado_ultima) < 1e-6
    assert out["gate_sample"].shape == (B,)
    torch.testing.assert_close(out["gate_sample"], torch.full((B,), esperado_ultima))
    assert abs(float(out["gate_mean_all_positions"]) - esperado_global) < 1e-6
    # las dos lecturas difieren con claridad: la global arrastra las L-1 posiciones no usadas
    assert abs(float(out["gate_mean"]) - float(out["gate_mean_all_positions"])) > 0.4


def test_gate_del_modelo_real_coincide_con_la_ultima_posicion():
    # Mismo invariante sin stub: se recalcula la fusión a mano y se compara.
    torch.manual_seed(0)
    model = HybridModel(n_vars=5, d_model=8, n_heads=2, dropout=0.0, d_emb=16, text_window=3, d_att_text=8).eval()
    B, L, M, K = 2, 6, 3, 4
    inputs = dict(
        x_num=torch.randn(B, L, 5),
        text_emb=torch.randn(B, M, 2, K, 16).half(),
        text_mask=torch.rand(B, M, 2, K) > 0.5,
        text_known=torch.ones(B, M, 2, K),
    )
    out = model(**inputs)
    with torch.no_grad():
        H, _ = model.tft(inputs["x_num"])
        T, _ = model.text(inputs["text_emb"], inputs["text_mask"], inputs["text_known"])
        _, gate, _ = model.fusion(H, T)
    torch.testing.assert_close(out["gate_mean"], gate[:, -1].mean())
    torch.testing.assert_close(out["gate_sample"], gate[:, -1].mean(dim=-1))
    torch.testing.assert_close(out["gate_mean_all_positions"], gate.mean())


def test_build_model_from_smoke_config():
    cfg = load_config("configs/smoke.yaml")
    model = build_model(cfg, n_vars=7)
    assert isinstance(model, HybridModel)
    assert model.text.pos_emb.shape[0] == cfg.news.text_window
