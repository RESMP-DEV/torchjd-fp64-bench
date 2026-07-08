"""Certified fp64 reference Gramian ``G_star`` and its mpmath cross-check.

``G_star`` is defined as the chunked fp64 GEMM Gramian of the actual Jacobian
``J`` used in a cell — never a target spectrum. All Phase 1 results are *binned*
by the measured condition number of ``G_star``, not by the constructor's target.

Chunking along ``n`` (the parameter axis) mirrors how the formation arms consume
``J`` and keeps peak memory bounded: we never hold more than one ``n_chunk``-wide
block of ``J`` plus the running ``m x m`` fp64 accumulator.

Validity boundary (documented, not enforced): fp64 has eps ~ 2.2e-16, and
accumulating ``n`` products inflates the worst-case error by roughly sqrt(n) in
the benign case. At n = 1e6 that's ~1e-13 relative, so the fp64 reference itself
becomes unreliable for kappa beyond ~1e12..1e13 at n = 1e6. The mpmath
certification below quantifies this at small sizes; the kappa grid marks 1e14 as
"beyond-reference-validity".
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from harness.dtype_utils import assert_dtype


@dataclass(frozen=True)
class ReferenceResult:
    """The certified reference Gramian plus measured statistics."""

    G_star: Tensor  # fp64, [m, m]
    cond_number: float  # measured 2-norm condition number of G_star
    fro_norm: float


def chunked_fp64_gramian(J: Tensor, n_chunks: int = 16) -> Tensor:
    """Compute ``G_star = sum_k J_k J_k^T`` in fp64, chunking along the column
    axis (n, the parameter axis).

    ``J`` is ``[m, n]``. It is split into ``n_chunks`` column blocks; each
    block is upcast to fp64 and its partial Gramian added to an fp64 accumulator.
    This is arm (C)'s formation path and also the definition of ground truth.

    Asserts ``J`` is fp32 or fp64 at entry (no silent cast); fp16 inputs must be
    upcast explicitly by the caller.
    """
    assert_dtype(J, (torch.float32, torch.float64), name="J in chunked_fp64_gramian")
    m, n = J.shape
    n_chunks = max(1, min(n_chunks, n))
    chunk = (n + n_chunks - 1) // n_chunks
    acc = torch.zeros((m, m), dtype=torch.float64, device=J.device)
    for start in range(0, n, chunk):
        Jk = J[:, start : start + chunk].to(torch.float64)
        acc += Jk @ Jk.T
    return acc


def condition_number(G: Tensor) -> float:
    """Measured 2-norm condition number of a symmetric PSD matrix.

    Uses ``torch.linalg.eigvalsh`` (symmetric eigensolver). For a PSD matrix
    this is ``lambda_max / lambda_min``; we clamp lambda_min away from zero to
    avoid div-by-zero on rank-deficient Gramians (the measured value is then a
    lower bound on the true condition number, which is the conservative choice
    for binning).
    """
    assert_dtype(G, "fp64", name="G in condition_number")
    eig = torch.linalg.eigvalsh(G)
    lam_max = float(eig[-1].item())
    lam_min = float(eig[0].item())
    if lam_max <= 0:
        return 1.0  # all-zero matrix; not really conditioned
    lam_min = max(lam_min, lam_max * 1e-300)
    return lam_max / lam_min


def build_reference(J: Tensor, n_chunks: int = 16) -> ReferenceResult:
    """Build the certified reference for a Jacobian and measure its stats."""
    G_star = chunked_fp64_gramian(J, n_chunks=n_chunks)
    cond = condition_number(G_star)
    fro = float(torch.linalg.matrix_norm(G_star).item())
    return ReferenceResult(G_star=G_star, cond_number=cond, fro_norm=fro)


# ---------------------------------------------------------------------------
# mpmath certification
# ---------------------------------------------------------------------------

def mpmath_gramian(J: Tensor, workdps: int = 50) -> Tensor:
    """Compute ``J J^T`` with mpmath at ``workdps`` decimal digits.

    Returns an fp64 tensor (downcast from the mpmath result). Used only at small
    sizes (m <= 16, n <= 1e4) to certify that the chunked fp64 reference is
    adequate. Slow; never call at full sweep sizes.
    """
    import mpmath as mp

    mp.mp.workdps = workdps
    J_np = J.detach().to(torch.float64).cpu().numpy()
    m, n = J_np.shape
    # Build the m x m Gramian with full precision summation.
    out = [[mp.mpf(0) for _ in range(m)] for _ in range(m)]
    for i in range(m):
        for j in range(i, m):
            s = mp.mpf(0)
            Ji = J_np[i]
            Jj = J_np[j]
            for k in range(n):
                s += mp.mpf(str(float(Ji[k]))) * mp.mpf(str(float(Jj[k])))
            out[i][j] = s
            out[j][i] = s
    # Downcast to fp64.
    import numpy as np

    arr = np.array([[float(mp.nstr(out[i][j], workdps)) for j in range(m)] for i in range(m)], dtype=np.float64)
    return torch.from_numpy(arr)


def certify_reference(J: Tensor, n_chunks: int = 16, workdps: int = 50) -> tuple[float, float]:
    """Compare the chunked fp64 reference against the mpmath 50-digit reference.

    Returns ``(max_abs_err, max_rel_err)``. Use at small sizes only. If the
    relative error is below ~1e-12, the fp64 reference is certified adequate at
    this size; extrapolate to the validity boundary noted in the module docstring.
    """
    G_fp64 = chunked_fp64_gramian(J, n_chunks=n_chunks)
    G_mp = mpmath_gramian(J, workdps=workdps)
    abs_err = (G_fp64 - G_mp).abs()
    max_abs = float(abs_err.max().item())
    denom = G_mp.abs().max().clamp(min=1e-30)
    max_rel = float((abs_err / denom).max().item())
    return max_abs, max_rel


def validity_boundary_note() -> str:
    """The honesty note about where the fp64 reference itself degrades."""
    return (
        "fp64 eps ~ 2.2e-16; sqrt(n)-scale accumulation of n products gives a "
        "worst-case relative error of roughly eps*sqrt(n) in the benign case. "
        "At n=1e6 this is ~1e-13, so the fp64 reference Gramian (and hence the "
        "measured condition number used for binning) degrades for kappa beyond "
        "~1e12..1e13 at n=1e6. The kappa=1e14 point in the sweep is therefore "
        "flagged 'beyond-reference-validity' in all plots and tables."
    )


__all__ = [
    "ReferenceResult",
    "chunked_fp64_gramian",
    "condition_number",
    "build_reference",
    "mpmath_gramian",
    "certify_reference",
    "validity_boundary_note",
]
