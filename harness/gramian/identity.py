"""Identity-based correctness metrics.

Every metric is computed from ``G_star`` and a weight vector ``w`` alone, in
fp64, without rematerializing the Jacobian ``J``. This is the key trick that
makes ground-truth evaluation feasible at ``n = 1e7``.

Identities (with ``d = J^T w``, ``G_star = J J^T``, ``g_i`` the i-th row of
``J``, ``e_i`` the i-th standard basis vector):

    <d, g_i> = (J^T w)^T (J^T e_i) = w^T J J^T e_i = w^T G_star e_i = (G_star w)[i]
    ||d||^2  = w^T J J^T w        = w^T G_star w
    ||g_i||^2 = e_i^T J J^T e_i   = (G_star)[i, i]

The cone-violation test (UPGrad's non-conflict guarantee) asks whether there
exists ``i`` with ``<d, g_i> < -tau * ||d|| * ||g_i||``. All three quantities on
the right are expressible via the identities above.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from harness.dtype_utils import assert_dtype, fp64


@dataclass(frozen=True)
class IdentityMetrics:
    """Correctness metrics for one (G_star, w) pair, all in fp64.

    Attributes:
        violation_rate_tau0: fraction of i with <d,g_i> < 0.
        violation_rate_tau1e6: fraction with <d,g_i> < -1e-6 * ||d|| * ||g_i||.
        max_normalized_violation: max over i of -<d,g_i>/(||d||*||g_i||),
            non-negative; >0 means at least one cone violation.
        cos_angles: per-i cosine <d,g_i>/(||d||*||g_i||), length m.
        d_norm: ||d|| = sqrt(w^T G_star w).
    """

    violation_rate_tau0: float
    violation_rate_tau1e6: float
    max_normalized_violation: float
    cos_angles: Tensor
    d_norm: float


def inner_products(G_star: Tensor, w: Tensor) -> Tensor:
    """``<d, g_i>`` for all i, i.e. the vector ``G_star w``.

    Asserts fp64 inputs: every metric must be evaluated in fp64 per the brief,
    never in the formation arm's working dtype.
    """
    assert_dtype(G_star, "fp64", name="G_star")
    assert_dtype(w, "fp64", name="w")
    return G_star @ w


def d_squared_norm(G_star: Tensor, w: Tensor) -> Tensor:
    """``||d||^2 = w^T G_star w`` (a scalar tensor)."""
    assert_dtype(G_star, "fp64", name="G_star")
    assert_dtype(w, "fp64", name="w")
    return (w @ G_star) @ w


def grad_squared_norms(G_star: Tensor) -> Tensor:
    """``||g_i||^2`` for all i = the diagonal of ``G_star``."""
    assert_dtype(G_star, "fp64", name="G_star")
    return G_star.diagonal()


def cosine_angles(G_star: Tensor, w: Tensor) -> Tensor:
    """Per-i cosine of the angle between ``d = J^T w`` and ``g_i``.

    Uses the identity form. Returns a length-``m`` fp64 vector. Values in
    [-1, 1]; negative means cone violation (UPGrad guarantee broken for that i).

    Asserts fp64 inputs: callers that hold an fp32 weight vector (the formation
    arm's output dtype) must upcast first. :func:`compute_metrics` does this.
    """
    assert_dtype(G_star, "fp64", name="G_star")
    assert_dtype(w, "fp64", name="w")
    inner = inner_products(G_star, w)  # <d, g_i>
    d_sq = d_squared_norm(G_star, w)
    g_sq = grad_squared_norms(G_star)
    denom_sq = d_sq * g_sq
    # Avoid division by zero for zero gradients/zero direction.
    denom = torch.sqrt(torch.clamp(denom_sq, min=0.0))
    safe = denom > 0
    cos = torch.zeros_like(inner)
    cos[safe] = inner[safe] / denom[safe]
    return cos


def compute_metrics(G_star: Tensor, w: Tensor, tau_grid: tuple[float, ...] = (0.0, 1e-6)) -> IdentityMetrics:
    """Compute the full metric bundle for one (G_star, w) pair.

    ``G_star`` and ``w`` are upcast to fp64 internally; the caller may pass any
    floating dtype (the formation arm's output dtype), since the brief mandates
    *evaluating* metrics in fp64 regardless of how ``w`` was produced.
    """
    G64 = fp64(G_star)
    w64 = fp64(w)
    cos = cosine_angles(G64, w64)  # length m
    m = cos.numel()
    # violation rate at each tau: fraction of i with cos < -tau.
    rates = {tau: float((cos < -tau).to(torch.float64).mean().item()) for tau in tau_grid}
    max_viol = float((-cos).clamp(min=0.0).max().item())  # >=0; >0 iff any violation
    d_norm = float(torch.sqrt(torch.clamp(d_squared_norm(G64, w64), min=0.0)).item())
    return IdentityMetrics(
        violation_rate_tau0=rates.get(0.0, 0.0),
        violation_rate_tau1e6=rates.get(1e-6, 0.0),
        max_normalized_violation=max_viol,
        cos_angles=cos,
        d_norm=d_norm,
    )


def relative_weight_error(w: Tensor, w_star: Tensor) -> float:
    """``||w - w_star||_inf / max(||w_star||_inf, eps)`` in fp64.

    Asserts fp64 inputs; callers upcast before calling.
    """
    assert_dtype(w, "fp64", name="w")
    assert_dtype(w_star, "fp64", name="w_star")
    denom = float(w_star.abs().max().item())
    denom = max(denom, 1e-30)
    return float((w - w_star).abs().max().item() / denom)


def angular_error_deg(G_star: Tensor, w: Tensor, w_star: Tensor) -> float:
    """Angle between ``d = J^T w`` and ``d_star = J^T w_star`` in degrees, via
    ``cos(angle) = (w^T G w_star) / (sqrt(w^T G w) * sqrt(w_star^T G w_star))``.

    Asserts fp64 inputs; callers upcast before calling.
    """
    assert_dtype(G_star, "fp64", name="G_star")
    assert_dtype(w, "fp64", name="w")
    assert_dtype(w_star, "fp64", name="w_star")
    num = float((w @ G_star @ w_star).item())
    dw = float(torch.sqrt(torch.clamp((w @ G_star @ w), min=0.0)).item())
    ds = float(torch.sqrt(torch.clamp((w_star @ G_star @ w_star), min=0.0)).item())
    denom = dw * ds
    if denom <= 0:
        return 0.0
    cos = max(-1.0, min(1.0, num / denom))
    import math

    return math.degrees(math.acos(cos))


__all__ = [
    "IdentityMetrics",
    "inner_products",
    "d_squared_norm",
    "grad_squared_norms",
    "cosine_angles",
    "compute_metrics",
    "relative_weight_error",
    "angular_error_deg",
]
