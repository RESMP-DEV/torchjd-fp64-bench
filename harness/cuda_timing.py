"""CUDA-event timing with correct synchronization.

The brief mandates: "Report a per-step latency decomposition (transfer, GEMM,
solve) using CUDA events with correct synchronization." The correct-sync pattern:

  - Use ``torch.cuda.Event(enable_timing=True)`` pairs.
  - Both events go on the *same* stream as the work being timed.
  - Call ``torch.cuda.synchronize()`` (or ``event.synchronize()`` on the ending
    event) before reading ``.elapsed_time()``.
  - To decompose transfer vs compute, time the transfer and the compute on
    separate event pairs; do NOT rely on wall-clock time around async kernel
    launches.

On CPU-only hosts (this Mac) these helpers degrade gracefully: they fall back to
``time.perf_counter`` and record ``device='cpu'`` so the same code path runs
during Mac-side smoke tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, TypeVar

import torch

_T = TypeVar("_T")


@dataclass(frozen=True)
class Timed:
    """Result of a timed region."""

    elapsed_ms: float
    device: str  # "cuda:i" or "cpu"


def time_region(fn: Callable[[], _T], *, device: torch.device | str = "cpu",
                stream: torch.cuda.Stream | None = None) -> tuple[_T, Timed]:
    """Run ``fn()`` and return ``(result, Timed)`` with correct synchronization.

    On CUDA: a pair of ``enable_timing`` events on the given stream (or the
    current stream of ``device``), with ``end.synchronize()`` before reading
    ``start.elapsed_time(end)``. On CPU: ``time.perf_counter``.
    """
    device = torch.device(device)
    if device.type == "cuda" and torch.cuda.is_available():
        if stream is None:
            stream = torch.cuda.current_stream(device.index)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record(stream=stream)
        result = fn()
        end.record(stream=stream)
        end.synchronize()
        return result, Timed(elapsed_ms=float(start.elapsed_time(end)), device=str(device))
    import time

    t0 = time.perf_counter()
    result = fn()
    return result, Timed(elapsed_ms=(time.perf_counter() - t0) * 1000.0, device=str(device))


def median_over_reps(fn: Callable[[], object], *, reps: int, warmups: int,
                     device: torch.device | str = "cpu") -> float:
    """Run ``fn`` ``warmups + reps`` times and return the median elapsed_ms.

    Used by the GEMM microbenchmark in :mod:`harness.device_registry`.
    """
    import statistics

    device = torch.device(device)
    for _ in range(warmups):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device.index)
    times = []
    for _ in range(reps):
        _, t = time_region(fn, device=device)
        times.append(t.elapsed_ms)
    return statistics.median(times)


def bytes_per_step_gb(num_elements: int, dtype_bytes: int = 4) -> float:
    """Bytes moved, in GB, for a tensor of ``num_elements`` of the given dtype."""
    return num_elements * dtype_bytes / 1e9


__all__ = ["Timed", "time_region", "median_over_reps", "bytes_per_step_gb"]
