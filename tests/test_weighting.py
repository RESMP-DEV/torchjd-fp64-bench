"""Test that the fp64 reimplementations match torchjd's own outputs to 1e-10 rel.

This is the brief's hard requirement: "Validate the fp64 reimplementation
against torchjd's own output to relative tolerance 1e-10 on random
well-conditioned inputs before running any experiment."
"""

import pytest
import torch

from harness.weighting.validate import (
    validate_aligned_mtl,
    validate_mgda,
    validate_upgrad,
)


def test_upgrad_matches_torchjd_to_1e10():
    report = validate_upgrad(rtol=1e-10)
    assert report.passed, (
        f"UPGrad fp64 reimplementation drifted from torchjd: "
        f"max rel err {report.max_rel_err:.3e} > {report.rtol:.0e}"
    )


def test_aligned_mtl_matches_torchjd_to_1e10():
    report = validate_aligned_mtl(rtol=1e-10)
    assert report.passed, (
        f"AlignedMTL fp64 reimplementation drifted from torchjd: "
        f"max rel err {report.max_rel_err:.3e} > {report.rtol:.0e}"
    )


def test_mgda_matches_torchjd_to_1e10():
    report = validate_mgda(rtol=1e-10)
    assert report.passed, (
        f"MGDA fp64 reimplementation drifted from torchjd: "
        f"max rel err {report.max_rel_err:.3e} > {report.rtol:.0e}"
    )


def test_upgrad_fp32_gpu_solver_runs():
    """The torch-native FISTA solver must at least produce a feasible, non-trivial result.

    We do not assert it matches quadprog (that's the point of the fp32 arm — it
    drifts), only that it returns a finite length-m vector on a well-conditioned
    Gramian.
    """
    from harness.weighting.upgrad_fp import upgrad_weighting

    g = torch.Generator().manual_seed(0)
    A = torch.randn(6, 12, dtype=torch.float64, generator=g)
    G = (A @ A.T + 1e-3 * torch.eye(6, dtype=torch.float64)).to(torch.float32)
    w = upgrad_weighting(G, solve="fp32-gpu")
    assert w.shape == (6,)
    assert torch.isfinite(w).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_upgrad_torch_solver_does_not_retain_autograd_graph():
    """Iterative weighting must not build a graph from differentiable Gramians."""
    from harness.weighting.upgrad_fp import upgrad_weighting

    device = torch.device("cuda")
    base = torch.randn(
        4, 8, dtype=torch.float32, device=device, requires_grad=True
    )
    gramian = base @ base.T + 1e-3 * torch.eye(4, device=device)

    weights = upgrad_weighting(
        gramian,
        solve="fp32-gpu",
        solver_max_iter=50,
    )

    assert not weights.requires_grad
    assert weights.grad_fn is None
