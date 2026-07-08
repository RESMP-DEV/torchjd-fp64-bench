"""Test the identity-based metrics on a known Gramian.

If the identities are wrong, every Phase 1 number is wrong, so this is the most
load-bearing test in the suite. We verify the identity form against a directly
materialized Jacobian on a small problem where both are cheap.
"""

import torch

from harness.gramian.identity import (
    compute_metrics,
    d_squared_norm,
    grad_squared_norms,
    inner_products,
)
from harness.gramian.reference import chunked_fp64_gramian


def test_inner_products_match_direct_materialization():
    """<d, g_i> via G_star w must equal (J^T w)^T J via a real J."""
    torch.manual_seed(0)
    m, n = 6, 20
    J = torch.randn(m, n, dtype=torch.float64)
    G_star = chunked_fp64_gramian(J)
    w = torch.randn(m, dtype=torch.float64)
    # Identity form.
    ip_identity = inner_products(G_star, w)
    # Direct form: d = J^T w, then <d, g_i> = (J d)[i] = (J J^T w)[i] = (G_star w)[i].
    # Equivalent sanity: compute d then project onto each row of J.
    d = J.T @ w
    ip_direct = J @ d
    assert torch.allclose(ip_identity, ip_direct, atol=1e-9)


def test_d_squared_norm_matches_direct():
    """||d||^2 via w^T G w must equal ||J^T w||^2 directly."""
    torch.manual_seed(1)
    m, n = 5, 30
    J = torch.randn(m, n, dtype=torch.float64)
    G_star = chunked_fp64_gramian(J)
    w = torch.randn(m, dtype=torch.float64)
    d = J.T @ w
    direct = float((d @ d).item())
    identity = float(d_squared_norm(G_star, w).item())
    assert abs(direct - identity) / max(direct, 1e-30) < 1e-10


def test_grad_norms_are_diagonal():
    """||g_i||^2 must equal diag(G_star) and ||J[i,:]||^2."""
    torch.manual_seed(2)
    m, n = 4, 25
    J = torch.randn(m, n, dtype=torch.float64)
    G_star = chunked_fp64_gramian(J)
    direct = (J * J).sum(dim=1)
    identity = grad_squared_norms(G_star)
    assert torch.allclose(direct, identity, atol=1e-10)


def test_compute_metrics_zero_violation_for_mean_weights_on_identity_gramian():
    """With G_star = I and w = uniform positive, no cone violations: cos >= 0.

    cos_i = (G w)_i / (||d|| ||g_i||) = w_i / (||w|| * 1) > 0 for w > 0.
    """
    m = 8
    G_star = torch.eye(m, dtype=torch.float64)
    w = torch.ones(m, dtype=torch.float64) / m
    metrics = compute_metrics(G_star, w)
    assert metrics.violation_rate_tau0 == 0.0
    assert metrics.max_normalized_violation < 1e-12


def test_compute_metrics_detects_violation():
    """A deliberately conflicting weight vector must register violations.

    G_star with a negative off-diagonal creates conflict; picking w to point
    along the conflicting gradient yields < 0 cosines.
    """
    # G = [[1, -0.9], [-0.9, 1]] — highly conflicting pair.
    G_star = torch.tensor([[1.0, -0.9], [-0.9, 1.0]], dtype=torch.float64)
    # d = G w; pick w = [1, 0] so d = [1, -0.9], <d, g_2> = -0.9 < 0.
    w = torch.tensor([1.0, 0.0], dtype=torch.float64)
    metrics = compute_metrics(G_star, w)
    assert metrics.violation_rate_tau0 == 0.5  # one of two
    assert metrics.max_normalized_violation > 0.8
