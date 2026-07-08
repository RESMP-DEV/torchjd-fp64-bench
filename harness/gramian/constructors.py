"""Jacobian constructors that produce a *controlled* Gramian.

Two recipes, both required by the brief. Both report *measured* statistics
rather than trusting the targets; the downstream binning is by measured
condition number, never by target.

Recipe 1 — spectrum-exact (any n up to 1e6):
    Build ``G_target = Q Lambda Q^T`` with eigenvalues log-spaced from 1 down to
    1/kappa and a random orthogonal ``Q``. Realize a Jacobian with *exactly*
    this Gramian via ``J = L Qn^T`` where ``L = chol(G_target)`` and ``Qn`` is an
    ``n x m`` matrix with orthonormal columns (the Q factor of a Gaussian).
    Then ``J J^T = L Qn^T Qn L^T = L L^T = G_target``.

    Feasibility: forming ``Qn`` (n x m) and ``L`` (m x m) is fine for n up to
    ~1e6 and modest m. At n = 1e7 we drop exact orthonormality (Recipe 1 falls
    back to a Gaussian factor with approximate spectrum — see
    :func:`recipe1_spectrum_exact`'s ``exact`` flag).

Recipe 2 — conflict-explicit:
    ``g_i = c_i * s + r_i`` with a shared unit direction ``s``, a fraction ``p``
    of the coefficients ``c_i`` negative, and residuals ``r_i`` in the orthogonal
    complement with geometrically decaying norms. ``p`` and the decay rate are
    the knobs; kappa and the negative-cosine fraction are then *measured*.

The realistic-data arm (J stored fp32, optional fp16 with loss scaling) is
applied as a storage dtype in :mod:`harness.phase1`, not here — these
constructors return fp64 Jacobians by default so the reference is exact.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from harness.gramian.reference import build_reference, condition_number


@dataclass(frozen=True)
class ConstructedJacobian:
    """A constructed Jacobian plus its measured Gramian statistics."""

    J: Tensor  # [m, n], fp64
    G_star: Tensor  # [m, m], fp64 reference Gramian
    measured_kappa: float
    recipe: str
    target_kappa: float | None = None
    # Recipe 2 measured conflict stats (None for Recipe 1).
    measured_neg_cos_fraction: float | None = None
    notes: str = ""


# ---------------------------------------------------------------------------
# Recipe 1: spectrum-exact
# ---------------------------------------------------------------------------

def _log_spaced_eigenvalues(kappa: float, m: int, *, device: torch.device) -> Tensor:
    """Eigenvalues from 1 down to 1/kappa, log-spaced. fp64."""
    log_kappa = torch.log(torch.tensor(kappa, dtype=torch.float64, device=device))
    # m points from 0 to log_kappa inclusive.
    exponents = torch.linspace(0.0, float(log_kappa.item()), steps=m, dtype=torch.float64, device=device)
    return torch.exp(-exponents)  # exp(0)=1 ... exp(-log_kappa)=1/kappa


def _random_orthogonal(m: int, *, device: torch.device, generator: torch.Generator) -> Tensor:
    """Random m x m orthogonal matrix via QR of a Gaussian (Q factor)."""
    A = torch.randn(m, m, dtype=torch.float64, device=device, generator=generator)
    Q, R = torch.linalg.qr(A)
    # Make the QR sign-unambiguous: absorb the signs of R's diagonal into Q so
    # the distribution is Haar-uniform.
    sign = torch.sign(torch.diagonal(R))
    Q = Q * sign
    return Q


def recipe1_spectrum_exact(
    *,
    m: int,
    n: int,
    kappa: float,
    seed: int,
    device: torch.device | str = "cpu",
    exact: bool = True,
    n_chunks: int = 16,
) -> ConstructedJacobian:
    """Construct a Jacobian whose Gramian has (exactly, if ``exact``) spectrum
    log-spaced from 1 to 1/kappa.

    With ``exact=True`` (default, feasible n <= ~1e6): ``J = L Qn^T`` where
    ``L = chol(G_target)`` and ``Qn`` is ``n x m`` with orthonormal columns.
    Then ``J J^T = G_target`` exactly.

    With ``exact=False`` (for n = 1e7): ``J`` is a Gaussian ``n x m`` factor
    rescaled so its spectrum approximates the target; the measured kappa will
    deviate and is reported honestly.
    """
    device = torch.device(device)
    g = torch.Generator(device=device).manual_seed(seed)

    eigvals = _log_spaced_eigenvalues(kappa, m, device=device)
    Q = _random_orthogonal(m, device=device, generator=g)
    G_target = Q @ torch.diag(eigvals) @ Q.T

    if exact:
        L = torch.linalg.cholesky(G_target)  # m x m, lower-triangular
        # Qn: n x m with orthonormal columns. Thin QR of an n x m Gaussian.
        A = torch.randn(n, m, dtype=torch.float64, device=device, generator=g)
        Qn, Rn = torch.linalg.qr(A, mode="reduced")  # Qn: n x m
        sign = torch.sign(torch.diagonal(Rn))
        Qn = Qn * sign
        # J = L Qn^T  -> m x n. Then J J^T = L Qn^T Qn L^T = L L^T = G_target.
        J = L @ Qn.T
    else:
        # Gaussian factor with rescaled spectrum (approximate). Scale columns by
        # sqrt(eigenvalues) along the Q basis, then rotate back.
        sqrt_eig = torch.sqrt(eigvals)
        Z = torch.randn(m, n, dtype=torch.float64, device=device, generator=g)
        J = (Q * sqrt_eig.unsqueeze(0)) @ Z  # m x n, approximate spectrum

    ref = build_reference(J, n_chunks=n_chunks)
    return ConstructedJacobian(
        J=J,
        G_star=ref.G_star,
        measured_kappa=ref.cond_number,
        recipe="recipe1_spectrum_exact" if exact else "recipe1_gaussian_factor",
        target_kappa=kappa,
        notes="exact Cholesky+QR realization" if exact else "Gaussian factor, approximate spectrum",
    )


# ---------------------------------------------------------------------------
# Recipe 2: conflict-explicit
# ---------------------------------------------------------------------------

def recipe2_conflict_explicit(
    *,
    m: int,
    n: int,
    conflict_fraction: float,
    residual_decay: float,
    seed: int,
    device: torch.device | str = "cpu",
    n_chunks: int = 16,
) -> ConstructedJacobian:
    """Construct a Jacobian with an explicit shared-direction conflict structure.

    Each gradient is ``g_i = c_i * s + r_i`` where:
      - ``s`` is a shared unit direction in the n-dim parameter space,
      - a fraction ``conflict_fraction`` of the ``c_i`` are negative (conflicting),
      - ``r_i`` lies in the orthogonal complement of ``s`` with geometrically
        decaying norms (controls the spectrum's tail).

    ``conflict_fraction`` and ``residual_decay`` are knobs; the resulting kappa
    and negative-cosine fraction are *measured* and reported. Returns the
    Jacobian rows stacked as ``J[i, :] = g_i`` (shape ``[m, n]``).
    """
    device = torch.device(device)
    g = torch.Generator(device=device).manual_seed(seed)

    # Shared unit direction s in R^n.
    s = torch.randn(n, dtype=torch.float64, device=device, generator=g)
    s = s / s.norm()

    # Coefficients c_i: a fraction p negative, rest positive. Magnitudes ~ N(1, 0.3).
    c = (torch.randn(m, dtype=torch.float64, device=device, generator=g) * 0.3 + 1.0).abs()
    n_neg = int(round(conflict_fraction * m))
    if n_neg > 0:
        c[:n_neg] = -c[:n_neg]
    # Shuffle so negative coefficients aren't contiguous (more realistic).
    perm = torch.randperm(m, generator=g, device=device)
    c = c[perm]

    # Residuals r_i in the orthogonal complement of s, with geometrically
    # decaying norms. Build a random [m, n] matrix, project out s, then scale rows.
    R = torch.randn(m, n, dtype=torch.float64, device=device, generator=g)
    R = R - (R @ s).unsqueeze(1) * s.unsqueeze(0)  # orthogonalize against s
    # Row norms decay geometrically from 1 to residual_decay.
    row_norms = torch.logspace(0.0, torch.log10(torch.tensor(residual_decay)), steps=m, dtype=torch.float64, device=device)
    R = R / R.norm(dim=1, keepdim=True).clamp(min=1e-30) * row_norms.unsqueeze(1)

    # J[i, :] = c_i * s + r_i.
    J = c.unsqueeze(1) * s.unsqueeze(0) + R

    ref = build_reference(J, n_chunks=n_chunks)
    # Measured negative-cosine fraction: fraction of off-diagonal G entries that
    # are negative (proxy for pairwise conflict among gradients).
    off = ref.G_star[~torch.eye(m, dtype=torch.bool, device=device)]
    neg_cos_frac = float((off < 0).to(torch.float64).mean().item())

    return ConstructedJacobian(
        J=J,
        G_star=ref.G_star,
        measured_kappa=ref.cond_number,
        recipe="recipe2_conflict_explicit",
        target_kappa=None,
        measured_neg_cos_fraction=neg_cos_frac,
        notes=f"conflict_fraction={conflict_fraction}, residual_decay={residual_decay}",
    )


__all__ = [
    "ConstructedJacobian",
    "recipe1_spectrum_exact",
    "recipe2_conflict_explicit",
]
