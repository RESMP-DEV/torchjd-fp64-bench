"""Gramian constructors, reference, and identity-based metrics.

This subpackage implements the mathematical core of Phase 1:

- :mod:`harness.gramian.constructors` — the two required Jacobian recipes
  (spectrum-exact and conflict-explicit) that produce a Jacobian ``J`` with a
  *controlled* Gramian.
- :mod:`harness.gramian.reference` — the certified fp64 reference Gramian
  ``G_star`` (chunked fp64 GEMM of the actual ``J``), plus an mpmath
  50-decimal-digit cross-check at small sizes.
- :mod:`harness.gramian.identity` — all correctness metrics evaluated from
  ``G_star`` and a weight vector alone, never rematerializing ``J``.

The key identity (from the brief): with ``d = J^T w`` and ``G_star = J J^T``,

    <d, g_i> = w^T G_star e_i
    ||d||^2 = w^T G_star w
    ||g_i||^2 = (G_star)[i, i]

This removes any memory obstacle to ground truth at large ``n``.
"""
