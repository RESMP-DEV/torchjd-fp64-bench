"""Dtype/device-parametrized UPGrad weighting.

Mirrors torchjd's :class:`UPGradWeighting` math:

    w = sum_i P_dualcone(J^T e_i_diag_w_i)   realized as weights via
    U = diag(pref_weights(G))                  [default: 1/m * I, the mean]
    W = projector(U, G)                        [m x m weight matrix]
    return sum(W, dim=0)                       [length-m weight vector]

where the projector solves, for each column u of U, the QP

    min_v  v^T G v   s.t.  v >= u        (equivalently -I v <= -u)

(See torchjd/_linalg/_dual_cone.py: the constraint is u <= v componentwise.)

Three solve backends, selectable to study where precision matters:

- ``"fp64-cpu"`` (the control): replicate torchjd exactly — convert G,u to numpy
  float64 on CPU and call qpsolvers.solve_qp(solver="quadprog"). This arm exists
  to certify the reimplementation matches torchjd to 1e-10.
- ``"fp64-gpu"`` (proposed): solve the QP in float64 on the Gramian's device
  using a torch-native accelerated projected-gradient solver.
- ``"fp32-gpu"`` (the failure-candidate arm): same torch solver but in float32.

The torch-native solver is FISTA with projection onto the box {v : v >= u}
(trivial clamp). The QP's quadratic has Lipschitz constant 2*lambda_max(G), so
step size 1/(2*lambda_max) guarantees convergence; we run enough iterations to
reach the tolerance requested.
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor

from harness.dtype_utils import assert_dtype, to_dtype, FP32, FP64

SolveBackend = Literal["fp64-cpu", "fp64-gpu", "fp32-gpu"]


# ---------------------------------------------------------------------------
# QP solver: min_v v^T G v s.t. v >= u
# ---------------------------------------------------------------------------

def _solve_qp_box(G: Tensor, u: Tensor, *, device: torch.device, dtype: torch.dtype,
                  max_iter: int = 5000, tol: float = 1e-12) -> Tensor:
    """Solve min_v v^T G v s.t. v >= u via FISTA on the GPU/CPU in the given dtype.

    The constraint set {v : v >= u} is a box; projection is ``torch.clamp(v, min=u)``.
    Gradient of (1/2) v^T (2G) v is 2 G v; the quadratic's Lipschitz constant is
    2*lambda_max(G), so the FISTA step is 1/(2*lambda_max(G) + eps).

    Converges to the true optimum on PSD G. For the fp64 control we instead call
    qpsolvers (see :func:`_solve_qp_quadprog`); this torch solver is used only
    for the dtype-study arms where we are measuring drift, not asserting
    bit-exactness to quadprog.
    """
    m = G.shape[0]
    lam_max = torch.linalg.eigvalsh(G)[-1].clamp(min=1e-30)
    step = 1.0 / (2.0 * lam_max + 1e-30)

    v = torch.clamp(u.clone(), min=u)  # feasible start
    y = v.clone()
    t = 1.0
    for _ in range(max_iter):
        grad = 2.0 * (G @ y)
        v_new = torch.clamp(y - step * grad, min=u)
        t_new = 0.5 * (1.0 + (1.0 + 4.0 * t * t) ** 0.5)
        y = v_new + ((t - 1.0) / t_new) * (v_new - v)
        moved = float((v_new - v).abs().max().item())
        v = v_new
        t = t_new
        if moved < tol:
            break
    return v


def _solve_qp_quadprog(G: Tensor, u: Tensor) -> Tensor:
    """Replicate torchjd's QuadprogProjector path exactly: numpy float64 on CPU.

    min_v v^T G v  s.t.  -I v <= -u   ->   solve_qp(G, 0, -I, -u, solver='quadprog')
    """
    import numpy as np
    from qpsolvers import solve_qp

    m = G.shape[0]
    G_np = G.detach().to(torch.float64).cpu().numpy().astype(np.float64)
    u_np = u.detach().to(torch.float64).cpu().numpy().astype(np.float64)
    # apply_along_axis over the last axis of U (here a single vector).
    w = solve_qp(G_np, np.zeros(m), -np.eye(m), -u_np, solver="quadprog")
    if w is None:
        raise ValueError("quadprog failed to solve the QP (G may have large values).")
    return torch.as_tensor(w, dtype=torch.float64, device=G.device)


# ---------------------------------------------------------------------------
# UPGrad weighting, dtype/device-parametrized
# ---------------------------------------------------------------------------

def _default_pref_weights(m: int, *, device: torch.device, dtype: torch.dtype) -> Tensor:
    """Default preference weights: uniform 1/m (the Mean weighting)."""
    return torch.full((m,), 1.0 / m, dtype=dtype, device=device)


def upgrad_weighting(
    G: Tensor,
    *,
    solve: SolveBackend = "fp64-cpu",
    pref_weights: Tensor | None = None,
    norm_eps: float = 1e-4,
    reg_eps: float = 1e-4,
    solver_max_iter: int = 5000,
    solver_tol: float = 1e-12,
) -> Tensor:
    """Compute UPGrad weights from a Gramian, with selectable solve precision.

    Parameters mirror torchjd's :class:`UPGradWeighting` / :class:`QuadprogProjector`
    defaults (norm_eps=reg_eps=1e-4) so the fp64-cpu arm matches torchjd exactly.

    Args:
        G: m x m Gramian (PSD). Any fp dtype; cast to the solve dtype internally.
        solve: which backend and precision to use.
        pref_weights: optional length-m preference vector (default uniform 1/m).
        norm_eps, reg_eps: torchjd's normalization/regularization epsilons.
    Returns:
        length-m weight vector in the solve backend's dtype/device.
    """
    assert_dtype(G, (torch.float32, torch.float64), name="G in upgrad_weighting")

    # Determine working dtype/device from the solve backend.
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
        pref = _default_pref_weights(m, device=work_device, dtype=work_dtype)
    else:
        pref = pref_weights.to(dtype=work_dtype, device=work_device)

    # Replicate torchjd's normalize + regularize (torchjd/_linalg/_gramian.py).
    # normalize: divide by sum of diagonal unless that sum < norm_eps.
    sq_fro = Gw.diagonal().sum()
    Gw = torch.where(sq_fro < norm_eps, torch.zeros_like(Gw), Gw / sq_fro.clamp(min=norm_eps))
    # regularize: add reg_eps * I.
    Gw = Gw + reg_eps * torch.eye(m, dtype=work_dtype, device=work_device)

    # U = diag(pref_weights). projector solves the QP for each u_i = pref_i * e_i.
    # We store each projection as a column of W: W[:, i] = project(pref_i * e_i).
    # The aggregated weight is the sum over the preference index i, i.e. sum
    # across columns: result[j] = sum_i W[j, i]. (Matches torchjd's
    # apply_along_axis(axis=-1) over rows of diag(pref) followed by sum(dim=0).)
    W = torch.zeros((m, m), dtype=work_dtype, device=work_device)
    for i in range(m):
        u = torch.zeros(m, dtype=work_dtype, device=work_device)
        u[i] = pref[i]
        if solve == "fp64-cpu":
            w_col = _solve_qp_quadprog(Gw, u)
            # quadprog returns float64 on CPU; cast back to work dtype/device.
            w_col = w_col.to(dtype=work_dtype, device=work_device)
        else:
            w_col = _solve_qp_box(Gw, u, device=work_device, dtype=work_dtype,
                                  max_iter=solver_max_iter, tol=solver_tol)
        W[:, i] = w_col
    return W.sum(dim=1)


__all__ = ["upgrad_weighting", "SolveBackend"]
