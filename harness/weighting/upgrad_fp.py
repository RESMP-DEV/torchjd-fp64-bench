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
# QP solver: min_v v^T G v s.t. v >= u  (batched over m preference vectors)
# ---------------------------------------------------------------------------

def _solve_qp_box_batched(G: Tensor, U: Tensor, *, lam_max: Tensor,
                          max_iter: int = 2000, tol: float = 1e-12,
                          check_every: int = 25) -> Tensor:
    """Solve min_v v^T G v s.t. v >= u for ALL m preference vectors at once.

    ``U`` is ``[m, m]`` — each row is a preference vector u_i = pref_i * e_i.
    Returns ``V`` of shape ``[m, m]`` where ``V[i]`` is the solution for ``U[i]``.
    FISTA is applied to the whole batch simultaneously: one ``G @ V.T`` matmul
    per iteration handles all m vectors, so the per-iteration CUDA launch
    overhead is paid once instead of m times. This is the difference between
    ~13s and ~50ms for m=16 on a 3090.

    The constraint set {v : v >= u} is a box; per-row projection is clamp.
    Gradient of (1/2) v^T (2G) v is 2 G v, batched as 2 (G @ V.T).T. The
    Lipschitz constant is 2*lambda_max(G) (same for all rows since they share G),
    so the step size is 1/(2*lam_max).

    ``lam_max`` is precomputed once by the caller. ``check_every`` limits CUDA
    syncs: we only test convergence every N iterations.
    """
    step = 1.0 / (2.0 * lam_max.clamp(min=1e-30) + 1e-30)

    V = torch.clamp(U.clone(), min=U)  # feasible start, [m, m]
    V_prev = V.clone()
    Y = V.clone()
    t = 1.0
    for it in range(max_iter):
        # grad_i = 2 G y_i for all i:  (G @ Y.T) is [m, m], transpose -> per-row grads.
        grad = 2.0 * (G @ Y.T).T  # [m, m]
        V_new = torch.clamp(Y - step * grad, min=U)
        t_new = 0.5 * (1.0 + (1.0 + 4.0 * t * t) ** 0.5)
        Y = V_new + ((t - 1.0) / t_new) * (V_new - V)
        V, V_prev = V_new, V
        t = t_new
        if (it + 1) % check_every == 0:
            moved = float((V - V_prev).abs().max().item())
            V_prev = V.clone()
            if moved < tol:
                break
    return V  # [m, m], row i solves U[i]


def _solve_qp_box(G: Tensor, u: Tensor, *, device: torch.device, dtype: torch.dtype,
                  lam_max: Tensor, max_iter: int = 2000, tol: float = 1e-12,
                  check_every: int = 25) -> Tensor:
    """Solve min_v v^T G v s.t. v >= u for a single vector (thin wrapper around
    the batched solver). Kept for the single-vector API; the caller normally
    uses the batched path directly via :func:`_solve_qp_box_batched`.
    """
    U = u.unsqueeze(0)  # [1, m]
    V = _solve_qp_box_batched(G, U, lam_max=lam_max, max_iter=max_iter, tol=tol, check_every=check_every)
    return V[0]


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

    # Compute lam_max once for all m FISTA solves (eigvalsh is a CUDA sync point
    # we don't want to repeat m times). Used only by the torch-native solver arms.
    if solve != "fp64-cpu":
        # Weight selection is not part of the model's backward graph. Detaching
        # here prevents FISTA's thousands of iterations from retaining autograd
        # history when the Gramian came directly from a differentiable engine.
        Gw = Gw.detach()
        lam_max = torch.linalg.eigvalsh(Gw)[-1].detach()
        # Dtype-appropriate FISTA tolerance: fp32 cannot reach 1e-12 (below its
        # epsilon ~1.2e-7), so asking for it makes the solver run all max_iter
        # iterations futilely (~5x slower on GPU). Floor the tolerance at ~100x
        # the dtype epsilon: fp64 -> 1e-12 (solver_tol), fp32 -> ~1e-5. The fp32
        # arm is *supposed* to drift at fp32 precision, so early-exit there is
        # correct, not a loss of rigor.
        dtype_floor = 100.0 * torch.finfo(work_dtype).eps
        effective_tol = max(solver_tol, float(dtype_floor))

    # U = diag(pref_weights): each row i is the preference vector u_i = pref_i * e_i.
    # The projector solves the QP min_v v^T G v s.t. v >= u_i for each i.
    U = torch.diag(pref)  # [m, m], rows are preference vectors
    if solve == "fp64-cpu":
        # quadprog is numpy-only and not batchable; loop over rows (it's CPU,
        # fast at ~0.5s total for m=16, and this is the torchjd-exact control arm).
        W = torch.zeros((m, m), dtype=work_dtype, device=work_device)
        for i in range(m):
            w_col = _solve_qp_quadprog(Gw, U[i])
            W[:, i] = w_col.to(dtype=work_dtype, device=work_device)
        # W[:, i] = projection of u_i; aggregate by summing across i (the pref index).
        return W.sum(dim=1)

    # Batched FISTA: solve all m preference vectors in one set of launches.
    # V[i] = projection of u_i. Aggregate: result[j] = sum_i V[i, j].
    V = _solve_qp_box_batched(Gw, U.detach(), lam_max=lam_max,
                              max_iter=solver_max_iter, tol=effective_tol)
    return V.sum(dim=0)


__all__ = ["upgrad_weighting", "SolveBackend"]
