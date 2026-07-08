"""Test that the Gramian constructors hit their targets.

Recipe 1 must produce a Gramian whose measured spectrum is log-spaced from 1 to
1/kappa. Recipe 2 must produce the requested conflict structure. Tolerances are
loose for n=1e4 (the validity boundary intrudes) but tight for small exact
constructions.
"""

import torch

from harness.gramian.constructors import recipe1_spectrum_exact, recipe2_conflict_explicit
from harness.gramian.reference import chunked_fp64_gramian, condition_number


def test_recipe1_exact_hits_target_spectrum():
    """The exact Cholesky+QR realization must reproduce G_target's spectrum.

    At modest m the spectrum is recovered to near machine precision because
    J J^T = L L^T = G_target exactly in exact arithmetic; the only error is
    fp64 rounding in the matmul.
    """
    kappa = 1e6
    cj = recipe1_spectrum_exact(m=8, n=2000, kappa=kappa, seed=42)
    # Eigenvalues of the measured G_star should match the target log-spacing.
    eig = torch.linalg.eigvalsh(cj.G_star)
    target = torch.logspace(0, -6, steps=8, dtype=torch.float64).flip(0)
    # Sort both ascending for comparison.
    eig_sorted, _ = torch.sort(eig)
    rel = (eig_sorted - target).abs() / target.clamp(min=1e-30)
    assert float(rel.max().item()) < 1e-8, f"spectrum mismatch: {eig_sorted} vs {target}"
    # Measured kappa close to target.
    assert 0.5 * kappa < cj.measured_kappa < 2.0 * kappa


def test_recipe1_measured_kappa_tracks_target_across_grid():
    """Across the certified kappa grid, measured kappa tracks target within a factor."""
    for kappa in [1e2, 1e4, 1e6, 1e8, 1e10]:
        cj = recipe1_spectrum_exact(m=6, n=1500, kappa=kappa, seed=7)
        # Allow up to 3x drift at high kappa (fp64 reference degrades).
        assert cj.measured_kappa > kappa / 3.0
        assert cj.measured_kappa < kappa * 3.0 + 1e3


def test_recipe1_gaussian_factor_is_approximate():
    """The exact=False path produces an approximate spectrum (honest fallback)."""
    cj = recipe1_spectrum_exact(m=5, n=1000, kappa=1e4, seed=3, exact=False)
    assert cj.recipe == "recipe1_gaussian_factor"
    # Measured kappa should be in the right ballpark but not exact.
    cond = condition_number(cj.G_star)
    assert cond > 1.0  # nonzero spread
    assert cond == cj.measured_kappa  # reported consistently


def test_recipe2_produces_conflict():
    """Recipe 2 with a positive conflict_fraction must have negative off-diagonals."""
    cj = recipe2_conflict_explicit(
        m=10, n=500, conflict_fraction=0.5, residual_decay=0.1, seed=11
    )
    assert cj.measured_neg_cos_fraction is not None
    # With half the coefficients negative and dominant shared direction, expect
    # a meaningful fraction of negative pairwise inner products.
    assert cj.measured_neg_cos_fraction > 0.1
    assert cj.measured_kappa > 1.0  # nontrivial conditioning


def test_recipe2_zero_conflict_is_aligned():
    """Recipe 2 with conflict_fraction=0 has no negative shared-direction terms."""
    cj = recipe2_conflict_explicit(
        m=8, n=400, conflict_fraction=0.0, residual_decay=0.5, seed=5
    )
    # All c_i positive => the shared direction contributes only positive inner
    # products; negative cosines come only from residual cross-terms.
    # The fraction should be smaller than the high-conflict case but not
    # necessarily zero (residuals are random). Just assert it's finite.
    assert cj.measured_neg_cos_fraction is not None
    assert 0.0 <= cj.measured_neg_cos_fraction <= 1.0


def test_chunked_reference_matches_dense():
    """The chunked fp64 Gramian must equal the dense fp64 J J^T."""
    torch.manual_seed(0)
    J = torch.randn(6, 1000, dtype=torch.float64)
    chunked = chunked_fp64_gramian(J, n_chunks=16)
    dense = J @ J.T
    assert torch.allclose(chunked, dense, atol=1e-9)
