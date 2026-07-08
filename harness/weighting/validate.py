"""Validate the fp64 reimplementations against torchjd's own weightings.

The brief mandates: "Validate the fp64 reimplementation against torchjd's own
output to relative tolerance 1e-10 on random well-conditioned inputs before
running any experiment."

We compare, on the same random fp64 Gramians:
  - :func:`harness.weighting.upgrad_weighting` (solve="fp64-cpu")  vs torchjd.UPGradWeighting
  - :func:`harness.weighting.aligned_mtl_weighting` (solve="fp64-cpu") vs torchjd.AlignedMTLWeighting
  - :func:`harness.weighting.mgda_weighting` (solve="fp64-cpu") vs torchjd.MGDAWeighting

The fp64-cpu UPGrad arm uses qpsolvers exactly as torchjd does, so this is a
near-exact path equivalence check (modulo the torch-native FISTA solver not
being used here). AlignedMTL and MGDA are pure-torch in both, so the match
should be at machine precision.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from harness.weighting.aligned_mtl_fp import aligned_mtl_weighting
from harness.weighting.mgda_fp import mgda_weighting
from harness.weighting.upgrad_fp import upgrad_weighting


@dataclass(frozen=True)
class ValidationReport:
    """Per-aggregator max relative error vs torchjd, plus the worst-case tensor."""

    aggregator: str
    max_rel_err: float
    n_trials: int
    sample_m_values: tuple[int, ...]
    passed: bool
    rtol: float


def _random_well_conditioned_gramian(m: int, seed: int) -> Tensor:
    """A random fp64 PSD Gramian with modest condition number (~1e2..1e4).

    We build ``G = A A^T + eps I`` for a Gaussian A; the resulting spectrum is
    well-conditioned enough that all solvers are in their comfort zone, so any
    mismatch is a reimplementation bug, not numerical drift.
    """
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(m, m * 2, dtype=torch.float64, generator=g)
    G = A @ A.T + 1e-3 * torch.eye(m, dtype=torch.float64)
    return G


def _rel_err(a: Tensor, b: Tensor) -> float:
    denom = b.abs().max().item()
    denom = max(denom, 1e-30)
    return float((a - b).abs().max().item() / denom)


def validate_upgrad(m_values: tuple[int, ...] = (4, 8, 16), trials: int = 5,
                    rtol: float = 1e-10) -> ValidationReport:
    """Compare upgrad_weighting(fp64-cpu) to torchjd.UPGradWeighting."""
    from torchjd.aggregation import UPGradWeighting

    worst = 0.0
    for m in m_values:
        for trial in range(trials):
            G = _random_well_conditioned_gramian(m, seed=1000 * m + trial)
            ours = upgrad_weighting(G, solve="fp64-cpu")
            theirs = UPGradWeighting()(G)
            worst = max(worst, _rel_err(ours.to(torch.float64), theirs.to(torch.float64)))
    return ValidationReport(
        aggregator="upgrad",
        max_rel_err=worst,
        n_trials=len(m_values) * trials,
        sample_m_values=m_values,
        passed=worst <= rtol,
        rtol=rtol,
    )


def validate_aligned_mtl(m_values: tuple[int, ...] = (4, 8, 16), trials: int = 5,
                         rtol: float = 1e-10) -> ValidationReport:
    """Compare aligned_mtl_weighting(fp64-cpu) to torchjd.AlignedMTLWeighting."""
    from torchjd.aggregation import AlignedMTLWeighting

    worst = 0.0
    for m in m_values:
        for trial in range(trials):
            G = _random_well_conditioned_gramian(m, seed=2000 * m + trial)
            ours = aligned_mtl_weighting(G, solve="fp64-cpu")
            theirs = AlignedMTLWeighting()(G)
            worst = max(worst, _rel_err(ours.to(torch.float64), theirs.to(torch.float64)))
    return ValidationReport(
        aggregator="alignedmtl",
        max_rel_err=worst,
        n_trials=len(m_values) * trials,
        sample_m_values=m_values,
        passed=worst <= rtol,
        rtol=rtol,
    )


def validate_mgda(m_values: tuple[int, ...] = (4, 8, 16), trials: int = 5,
                  rtol: float = 1e-10) -> ValidationReport:
    """Compare mgda_weighting(fp64-cpu) to torchjd.MGDAWeighting."""
    from torchjd.aggregation import MGDAWeighting

    worst = 0.0
    for m in m_values:
        for trial in range(trials):
            G = _random_well_conditioned_gramian(m, seed=3000 * m + trial)
            ours = mgda_weighting(G, solve="fp64-cpu")
            theirs = MGDAWeighting()(G)
            worst = max(worst, _rel_err(ours.to(torch.float64), theirs.to(torch.float64)))
    return ValidationReport(
        aggregator="mgda",
        max_rel_err=worst,
        n_trials=len(m_values) * trials,
        sample_m_values=m_values,
        passed=worst <= rtol,
        rtol=rtol,
    )


def validate_all(rtol: float = 1e-10) -> tuple[ValidationReport, ...]:
    """Run all three validations and return their reports."""
    return (validate_upgrad(rtol=rtol), validate_aligned_mtl(rtol=rtol), validate_mgda(rtol=rtol))


__all__ = [
    "ValidationReport",
    "validate_upgrad",
    "validate_aligned_mtl",
    "validate_mgda",
    "validate_all",
]
