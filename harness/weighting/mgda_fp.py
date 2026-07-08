"""Dtype/device-parametrized MGDA weighting (optional, Phase 1's third aggregator).

Mirrors torchjd's :class:`MGDAWeighting` Frank-Wolfe solver (Algorithm 2 of
Sener & Koltun 2018) exactly:

    alpha = uniform
    repeat up to max_iters:
        t = argmin_i (G alpha)_i
        gamma = line-search step minimizing ||sum_i alpha_i g_i||^2
        alpha <- (1-gamma) alpha + gamma e_t
        stop if gamma < epsilon

Pure-torch, so the solve backend only selects dtype/device — there is no QP.
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor

from harness.dtype_utils import assert_dtype, to_dtype, FP32, FP64

SolveBackend = Literal["fp64-cpu", "fp64-gpu", "fp32-gpu"]


def mgda_weighting(
    G: Tensor,
    *,
    solve: SolveBackend = "fp64-gpu",
    epsilon: float = 0.001,
    max_iters: int = 100,
) -> Tensor:
    """Compute MGDA weights from a Gramian via Frank-Wolfe, selectable precision."""
    assert_dtype(G, (torch.float32, torch.float64), name="G in mgda_weighting")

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
    alpha = torch.ones(m, dtype=work_dtype, device=work_device) / m
    for _ in range(max_iters):
        Ga = Gw @ alpha
        t = int(torch.argmin(Ga).item())
        e_t = torch.zeros(m, dtype=work_dtype, device=work_device)
        e_t[t] = 1.0
        a = float((alpha @ (Gw @ e_t)).item())
        b = float((alpha @ Ga).item())
        c = float((e_t @ (Gw @ e_t)).item())
        if c <= a:
            gamma = 1.0
        elif b <= a:
            gamma = 0.0
        else:
            gamma = (b - a) / (b + c - 2 * a)
        alpha = (1 - gamma) * alpha + gamma * e_t
        if gamma < epsilon:
            break
    return alpha


__all__ = ["mgda_weighting", "SolveBackend"]
