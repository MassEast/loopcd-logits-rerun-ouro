import torch

from loopcd.core import guide


def test_none_returns_zR():
    z_R, z_k = torch.randn(2, 3, 10), torch.randn(2, 3, 10)
    assert torch.equal(guide(z_R, z_k, "none"), z_R)


def test_fixed_matches_eq1():
    z_R, z_k = torch.randn(2, 3, 10), torch.randn(2, 3, 10)
    assert torch.allclose(guide(z_R, z_k, "fixed", omega=0.5), 1.5 * z_R - 0.5 * z_k)


def test_adaptive_strength_per_position():
    # confident position: p1 ~ 1 -> omega ~ 0 ; tied top-2 -> omega = omega_max
    z_R = torch.tensor([[[50.0, 0.0, 0.0], [5.0, 5.0, -50.0]]])
    z_k = torch.zeros_like(z_R)
    g = guide(z_R, z_k, "adaptive", omega_max=1.0)
    assert torch.allclose(g[0, 0], z_R[0, 0], atol=1e-4)
    assert torch.allclose(g[0, 1], 2 * z_R[0, 1], atol=1e-4)


def test_adaptive_formula_random():
    z_R, z_k = torch.randn(4, 7, 50), torch.randn(4, 7, 50)
    p = torch.softmax(z_R, -1).topk(2, -1).values
    w = 1.5 * (1 - (p[..., :1] - p[..., 1:2]))
    assert torch.allclose(guide(z_R, z_k, "adaptive", omega_max=1.5), z_R + w * (z_R - z_k))
