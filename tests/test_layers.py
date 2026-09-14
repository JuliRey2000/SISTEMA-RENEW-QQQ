"""Tests de formas y comportamiento de GLU, GRN y GateAddNorm."""
import torch

from src.models.layers import GateAddNorm, GatedLinearUnit, GatedResidualNetwork


def test_glu_shape():
    glu = GatedLinearUnit(6, 4)
    assert glu(torch.randn(2, 5, 6)).shape == (2, 5, 4)


def test_grn_projects_and_uses_context():
    torch.manual_seed(0)
    grn = GatedResidualNetwork(6, 8, 4, d_context=3)
    x = torch.randn(2, 5, 6)
    c = torch.randn(2, 5, 3)
    out = grn(x, c)
    assert out.shape == (2, 5, 4)
    assert not torch.allclose(out, grn(x, torch.zeros_like(c)))
    same_dim = GatedResidualNetwork(4, 4, 4)
    assert isinstance(same_dim.skip, torch.nn.Identity)


def test_gate_add_norm_shape_and_gradient():
    gan = GateAddNorm(4)
    x = torch.randn(3, 4, requires_grad=True)
    out = gan(x, torch.randn(3, 4))
    assert out.shape == (3, 4)
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
