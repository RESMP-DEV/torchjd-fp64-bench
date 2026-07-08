"""Dtype/device-parametrized AlignedMTL weighting.

Mirrors torchjd's :class:`AlignedMTLWeighting` math exactly:

    w = pref_weights(G)                 [default: 1/m uniform]
    B = balance_transformation(G, scale_mode)
    return B @ w

where B is built from the eigendecomposition of G:

    lambda, V = eigh(G)
    keep the rank-r subspace (lambda > tol)
    sigma_inv = diag(1 / sqrt(lambda))
    scale = lambda_min | lambda_median | lambda_mean   (per scale_mode)
    B = sqrt(scale) * V @ sigma_inv @ V^T

This is the *other* fragile consumer of G flagged by the brief: torchjd's
implementation uses ``torch.linalg.eigh`` directly (pure torch, no numpy), so the
eigendecomposition runs in whatever dtype the Gramian arrives in. Unlike UPGrad,
there is no implicit fp64-CPU safety net. This makes AlignedMTL the most
dtype-exposed of the three weightings studied here.
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor

from harness.dtype_utils import assert_dtype, to_dtype, FP32, FP64

ScaleMode = Literal["min", "median", "rmse"]
SolveBackend = Literal["fp64-cpu", "fp64-gpu", "fp32-gpu"]


def _balance_transformation(G: Tensor, scale_mode: ScaleMode = "min") -> Tensor:
    """Replicate AlignedMTLWeighting._compute_balance_transformation exactly."""
    lambda_, V = torch.linalg.eigh(G, UPLO="U")
    tol = torch.max(lambda_) * len(G) * torch.finfo(G.dtype).eps
    rank = int((lambda_ > tol).sum().item())

    if rank == 0:
        return torch.eye(len(G), dtype=G.dtype, device=G.device)

    order = torch.argsort(lambda_, dim=-1, descending=True)
    lambda_ = lambda_[order][:rank]
    V = V[:, order][:, :rank]

    sigma_inv = torch.diag(1.0 / lambda_.sqrt().clamp(min=1e-30))

    if scale_mode == "min":
        scale = lambda_[-1]
    elif scale_mode == "median":
        scale = torch.median(lambda_)
    elif scale_mode == "rmse":
        scale = lambda_.mean()
    else:
        raise ValueError(f"Invalid scale_mode={scale_mode!r}.")

    B = scale.sqrt() * (V @ sigma_inv @ V.T)
    return B


def aligned_mtl_weighting(
    G: Tensor,
    *,
    solve: SolveBackend = "fp64-gpu",
    pref_weights: Tensor | None = None,
    scale_mode: ScaleMode = "min",
) -> Tensor:
    """Compute AlignedMTL weights from a Gramian, with selectable solve precision.

    Because AlignedMTL is pure-torch (eigh), the solve backend only selects the
    working dtype/device — there is no separate QP. ``fp64-cpu`` and ``fp64-gpu``
    both run eigh in float64; ``fp32-gpu`` runs it in float32 (the arm that
    exposes eigh's dtype fragility).
    """
    assert_dtype(G, (torch.float32, torch.float64), name="G in aligned_mtl_weighting")

    if solve == "fp64-cpu":
        work_dtype = to_dtype(FP64)
        work_device = torch.device("cpu")
    elif solve == "fp64-gpu":
        work_dtype = to_dtype(FP64)
        work_device = G.device
    elif solve == "fp32-gpu":
        work_dtype = to_dtype(FP32)
        work_device = G.device
    else:
        raise ValueError(f"Unknown solve backend {solve!r}")

    Gw = G.to(dtype=work_dtype, device=work_device)
    m = Gw.shape[0]
    if pref_weights is None:
        pref = torch.full((m,), 1.0 / m, dtype=work_dtype, device=work_device)
    else:
        pref = pref_weights.to(dtype=work_dtype, device=work_device)

    B = _balance_transformation(Gw, scale_mode=scale_mode)
    return B @ pref


__all__ = ["aligned_mtl_weighting", "ScaleMode", "SolveBackend"]
