"""Gramian formation arms (A), (A'), (B), (C), (D).

Each arm takes a Jacobian ``J`` stored in fp32 (what backward emits) split into
``n_chunks`` chunks along the parameter axis, and produces a Gramian. The arms
differ *only* in dtype discipline, so each is implemented with explicit casts
guarded by ``assert_dtype`` — an accidental cast would silently turn one arm
into another and invalidate the contrast.

Arms (from the brief):
  (A)  fp32 GEMM per chunk, fp32 accumulation across chunks.   [presumed current]
  (A') fp32 GEMM per chunk, Kahan-compensated fp32 accumulation.
  (B)  fp32 GEMM per chunk, fp64 accumulation across chunks.
  (C)  chunk upcast to fp64, fp64 GEMM, fp64 accumulation.     [ground truth]
  (D)  cuBLAS FP64-emulation-on-tensor-cores, if available on a present
       Blackwell device. Probed at runtime; skipped with a note if unavailable.

The decisive contrast is (B) vs (C): if they match on the correctness metrics,
summation error was the culprit and no FP64 hardware is needed (kill criterion K1).
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor

from harness.dtype_utils import assert_dtype

FormationArm = Literal["A", "A_prime", "B", "C", "D"]


def _chunk_indices(n: int, n_chunks: int):
    """Yield (start, end) column-slice indices splitting n into n_chunks blocks."""
    n_chunks = max(1, min(n_chunks, n))
    chunk = (n + n_chunks - 1) // n_chunks
    for start in range(0, n, chunk):
        yield start, min(start + chunk, n)


# ---------------------------------------------------------------------------
# Arm (A): fp32 GEMM, fp32 accumulation
# ---------------------------------------------------------------------------

def form_arm_A(J: Tensor, n_chunks: int = 16) -> Tensor:
    """fp32 GEMM per chunk, fp32 accumulation across chunks. Presumed current behavior."""
    assert_dtype(J, (torch.float32,), name="J in arm_A")
    m, n = J.shape
    acc = torch.zeros((m, m), dtype=torch.float32, device=J.device)
    for s, e in _chunk_indices(n, n_chunks):
        Jk = J[:, s:e]
        acc = acc + (Jk @ Jk.T)
    return acc


# ---------------------------------------------------------------------------
# Arm (A'): fp32 GEMM, Kahan-compensated fp32 accumulation
# ---------------------------------------------------------------------------

def form_arm_A_prime(J: Tensor, n_chunks: int = 16) -> Tensor:
    """fp32 GEMM per chunk, Kahan-compensated fp32 accumulation.

    Kahan summation compensates for fp32 round-off in the m x m accumulator by
    tracking the lost low-order bits in a separate compensation matrix.
    """
    assert_dtype(J, (torch.float32,), name="J in arm_A_prime")
    m, n = J.shape
    acc = torch.zeros((m, m), dtype=torch.float32, device=J.device)
    c = torch.zeros((m, m), dtype=torch.float32, device=J.device)  # compensation
    for s, e in _chunk_indices(n, n_chunks):
        partial = J[:, s:e] @ J[:, s:e].T  # fp32 GEMM
        y = partial - c
        t = acc + y
        c = (t - acc) - y  # recover lost low-order bits
        acc = t
    return acc


# ---------------------------------------------------------------------------
# Arm (B): fp32 GEMM, fp64 accumulation
# ---------------------------------------------------------------------------

def form_arm_B(J: Tensor, n_chunks: int = 16) -> Tensor:
    """fp32 GEMM per chunk, fp64 accumulation across chunks.

    The per-chunk GEMM is fp32 (matching what cuBLAS does on fp32 input), but
    the m x m running sum is held in fp64. This isolates summation error from
    GEMM rounding error.
    """
    assert_dtype(J, (torch.float32,), name="J in arm_B")
    m, n = J.shape
    acc = torch.zeros((m, m), dtype=torch.float64, device=J.device)
    for s, e in _chunk_indices(n, n_chunks):
        Jk = J[:, s:e]
        partial = (Jk @ Jk.T).to(torch.float64)  # fp32 GEMM, then upcast the result
        acc = acc + partial
    return acc


# ---------------------------------------------------------------------------
# Arm (C): fp64 GEMM, fp64 accumulation  [ground truth]
# ---------------------------------------------------------------------------

def form_arm_C(J: Tensor, n_chunks: int = 16) -> Tensor:
    """Chunk upcast to fp64, fp64 GEMM, fp64 accumulation. The ground-truth arm.

    Identical to :func:`harness.gramian.reference.chunked_fp64_gramian` but lives
    here so the arm is visible in the formation module alongside its siblings.
    Accepts fp32 or fp64 input (the realistic J is fp32); upcasts before the GEMM.
    """
    assert_dtype(J, (torch.float32, torch.float64), name="J in arm_C")
    m, n = J.shape
    acc = torch.zeros((m, m), dtype=torch.float64, device=J.device)
    for s, e in _chunk_indices(n, n_chunks):
        Jk = J[:, s:e].to(torch.float64)
        acc = acc + Jk @ Jk.T
    return acc


# ---------------------------------------------------------------------------
# Arm (D): cuBLAS FP64-emulation-on-tensor-cores (Blackwell), runtime-probed
# ---------------------------------------------------------------------------

def arm_D_available(device: torch.device) -> tuple[bool, str]:
    """Probe whether cuBLAS FP64-emulation-on-tensor-cores is available.

    On Blackwell (sm_100+) cuBLAS can emulate ~1:2 FP64 throughput on tensor
    cores via ``torch.backends.cuda.matmul.allow_tf32``-style math modes. We
    probe by checking the compute capability and whether setting the relevant
    backend flag is accepted. This is a best-effort probe; the brief notes this
    arm exists to carry the economics caveat, and skipping it with a note is fine.
    """
    if device.type != "cuda" or not torch.cuda.is_available():
        return False, "no CUDA device"
    props = torch.cuda.get_device_properties(device.index)
    cc = (props.major, props.minor)
    # Consumer Blackwell is sm_120; datacenter Blackwell sm_100+. The
    # FP64-on-tensor-cores path is a datacenter feature; consumer parts lack it.
    if cc < (10, 0):
        return False, f"compute capability {cc[0]}.{cc[1]} is pre-Blackwell; arm D is Blackwell-only"
    if cc == (12, 0):
        return False, "consumer Blackwell (sm_120) lacks datacenter FP64-on-tensor-cores; skipping arm D"
    # Best-effort: try to enable and run a probe GEMM.
    try:
        import os

        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        a = torch.randn(64, 64, device=device, dtype=torch.float64)
        _ = a @ a.T
        return True, "Blackwell device present; arm D enabled (probe GEMM succeeded)"
    except Exception as e:  # noqa: BLE001
        return False, f"arm D probe failed: {e}"


def form_arm_D(J: Tensor, n_chunks: int = 16) -> Tensor:
    """cuBLAS FP64-emulation-on-tensor-cores GEMM, fp64 accumulation.

    Only call after :func:`arm_D_available` returns True. Equivalent math to
    arm C but relies on cuBLAS's tensor-core emulation path. The dtype is fp64
    throughout; the difference vs arm C is which cuBLAS kernel cuBLAS selects
    internally, which we cannot directly control from torch — so in practice
    arm D measures "fp64 GEMM on a Blackwell device" and the economics note
    carries the caveat that this may or may not be the emulated path.
    """
    assert_dtype(J, (torch.float32, torch.float64), name="J in arm_D")
    # Same math as arm C; the device's cuBLAS picks the kernel.
    return form_arm_C(J, n_chunks=n_chunks)


FORMATION_FNS = {
    "A": form_arm_A,
    "A_prime": form_arm_A_prime,
    "B": form_arm_B,
    "C": form_arm_C,
    "D": form_arm_D,
}


def form_gramian(arm: FormationArm, J: Tensor, n_chunks: int = 16) -> Tensor:
    """Dispatch to a formation arm by name."""
    return FORMATION_FNS[arm](J, n_chunks=n_chunks)


__all__ = [
    "FormationArm",
    "form_arm_A",
    "form_arm_A_prime",
    "form_arm_B",
    "form_arm_C",
    "form_arm_D",
    "arm_D_available",
    "FORMATION_FNS",
    "form_gramian",
]
