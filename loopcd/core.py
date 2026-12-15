"""LoopCD-Logits guidance rule, model-agnostic.

Liu et al., "Decoding Looped Transformers Better for (Almost) Free", arXiv 2610.02185, Sec. 3 (Eq. 1-3):
    guided = z_R + omega * (z_R - z_k)
    adaptive: omega = omega_max * (1 - (p1 - p2)), p1, p2 = top-2 probs of softmax(z_R)
Applied before any temperature / truncation (App. A, end).
"""

import torch

ARMS = ("none", "fixed", "adaptive")


def guide(z_R: torch.Tensor, z_k: torch.Tensor, arm: str, omega: float | None = None,
          omega_max: float | None = None) -> torch.Tensor:
    """z_R, z_k: [..., V] logits. Returns float32 guided logits of the same shape."""
    z_R = z_R.float()
    if arm == "none":
        return z_R
    z_k = z_k.float()
    if arm == "fixed":
        assert omega is not None and omega_max is None
        return z_R + omega * (z_R - z_k)
    if arm == "adaptive":
        assert omega_max is not None and omega is None
        top2 = torch.softmax(z_R, dim=-1).topk(2, dim=-1).values
        w = omega_max * (1.0 - (top2[..., 0:1] - top2[..., 1:2]))
        return z_R + w * (z_R - z_k)
    raise ValueError(f"unknown arm {arm!r}")
