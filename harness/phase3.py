"""Phase 3: placement and wall clock.

Four modes at instance-wise sizes B in {128, 512}, n in {1e6, 1e7}:
  (1) main GPU, fp32 everything (matches current behavior incl. CPU solve if so).
  (2) main GPU, fp64 GEMM for the Gramian. 1:64 penalty on consumer/Blackwell;
      zero-transfer strongest-deployment story on V100 (labeled when main is Volta).
  (3) sidecar: per-layer fp32 chunks over PCIe -> upcast -> fp64 GEMM+accum+solve
      on device 2 -> weights back. Measured with/without stream overlap.
  (4) fp64 CPU solve path, if current, to quantify the round trip.

Deliverable: the (n, B) envelope where each fp64 placement mode adds < 10% to
step time. Plus the price-performance table from the device-registry microbench.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from harness import config
from harness.csvlog import write_csv
from harness.cuda_timing import bytes_per_step_gb, time_region
from harness.device_registry import (
    DeviceRecord,
    annotate_economics,
    enumerate_devices,
    format_registry_table,
)
from harness.dtype_utils import to_dtype, FP32, FP64
from harness.formation import form_arm_A, form_arm_C
from harness.weighting.upgrad_fp import upgrad_weighting


@dataclass(frozen=True)
class Phase3Result:
    latency_csv: Path
    envelope_csv: Path
    priceperf_csv: Path
    registry_table_md: str


def _latency_mode(mode: int, B: int, n: int, main: torch.device,
                  sidecar: torch.device | None) -> dict:
    """Time one placement mode at (B, n). Returns a latency-decomposition row."""
    m = B
    row = {"mode": mode, "B": B, "n": n, "device": str(main)}
    # Synthetic fp32 Jacobian chunk (we time the *placement* cost, not a real net).
    J = torch.randn(m, n, dtype=torch.float32, device=main)

    if mode == 1:  # main GPU, fp32 everything
        _, t = time_region(lambda: form_arm_A(J, n_chunks=16), device=main)
        row["gemm_ms"] = t.elapsed_ms
        row["transfer_ms"] = 0.0
        G32 = form_arm_A(J, n_chunks=16)
        _, ts = time_region(lambda: upgrad_weighting(G32, solve="fp32-gpu"), device=main)
        row["solve_ms"] = ts.elapsed_ms
    elif mode == 2:  # main GPU, fp64 GEMM
        _, t = time_region(lambda: form_arm_C(J, n_chunks=16), device=main)
        row["gemm_ms"] = t.elapsed_ms
        row["transfer_ms"] = 0.0
        G64 = form_arm_C(J, n_chunks=16)
        _, ts = time_region(lambda: upgrad_weighting(G64, solve="fp64-gpu"), device=main)
        row["solve_ms"] = ts.elapsed_ms
    elif mode == 3 and sidecar is not None:  # sidecar
        # Transfer J to sidecar.
        def transfer() -> Tensor:
            return J.to(sidecar)

        _, tt = time_region(transfer, device=main)
        row["transfer_ms"] = tt.elapsed_ms
        J_sc = J.to(sidecar)

        def form_on_sidecar() -> Tensor:
            return form_arm_C(J_sc, n_chunks=16)

        _, tg = time_region(form_on_sidecar, device=sidecar)
        row["gemm_ms"] = tg.elapsed_ms
        G_sc = form_arm_C(J_sc, n_chunks=16)
        _, ts = time_region(lambda: upgrad_weighting(G_sc, solve="fp64-gpu"), device=sidecar)
        row["solve_ms"] = ts.elapsed_ms
    elif mode == 4:  # fp64 CPU solve round trip
        G32 = form_arm_A(J, n_chunks=16)
        _, ts = time_region(lambda: upgrad_weighting(G32, solve="fp64-cpu"), device="cpu")
        row["gemm_ms"] = 0.0
        row["transfer_ms"] = 0.0  # captured in solve (CPU round trip)
        row["solve_ms"] = ts.elapsed_ms
    else:
        row["gemm_ms"] = float("nan")
        row["transfer_ms"] = float("nan")
        row["solve_ms"] = float("nan")

    row["total_ms"] = row["gemm_ms"] + row["transfer_ms"] + row["solve_ms"]
    row["bytes_per_step_gb"] = bytes_per_step_gb(m * n, dtype_bytes=4)
    return row


def _envelope(rows: list[dict]) -> list[dict]:
    """For each (B, n), compute the overhead of each fp64 mode vs the fp32 baseline (mode 1).

    Deliverable: the (n, B) region where each fp64 mode adds < 10% to step time.
    """
    by_cell: dict[tuple[int, int], dict[int, float]] = {}
    for r in rows:
        cell = (r["B"], r["n"])
        by_cell.setdefault(cell, {})[r["mode"]] = r["total_ms"]
    out: list[dict] = []
    for (B, n), modes in by_cell.items():
        base = modes.get(1, float("nan"))
        for mode, total in modes.items():
            overhead = (total - base) / base if base > 0 else float("nan")
            out.append({
                "B": B, "n": n, "mode": mode,
                "total_ms": total, "baseline_ms": base,
                "overhead_fraction": overhead,
                "within_envelope": bool(overhead <= config.ENVELOPE_OVERHEAD_THRESHOLD) if overhead == overhead else False,
            })
    return out


def run(
    *,
    sidecar: str | None,
    prices: dict[str, float],
    power_limits: dict[str, float],
    quick: bool = False,
    seed: int = config.MASTER_SEED,
) -> Phase3Result:
    """Run Phase 3."""
    devices = enumerate_devices()
    main = torch.device("cuda", 0) if devices else torch.device("cpu")
    sc = torch.device(sidecar) if sidecar else None

    B_grid = (128,) if quick else config.PHASE3_BATCH_GRID
    n_grid = (int(1e5),) if quick else config.PHASE3_N_GRID

    rows: list[dict] = []
    available_modes = (1, 2, 4)
    if sc is not None and (not devices or sc.index < torch.cuda.device_count()):
        available_modes = available_modes + (3,)
    elif sidecar is not None and (not devices or torch.cuda.device_count() < 2):
        print("[phase3] --sidecar requested but only one CUDA device present; skipping mode 3 (single-GPU graceful degradation)")

    for B in B_grid:
        for n in n_grid:
            for mode in available_modes:
                try:
                    rows.append(_latency_mode(mode, B, n, main, sc))
                except Exception as e:  # noqa: BLE001
                    print(f"[phase3] mode {mode} at B={B}, n={n} failed: {e}")

    latency_csv = write_csv(rows, config.PATHS.phase3_latency_csv)
    envelope = _envelope(rows)
    envelope_csv = write_csv(envelope, config.PATHS.phase3_envelope_csv)

    # Price-performance table.
    annotated = annotate_economics(devices, prices, power_limits)
    pp_rows = [
        {
            "device": r.name, "compute_cap": f"{r.compute_capability[0]}.{r.compute_capability[1]}",
            "fp32_tflops": r.fp32_tflops, "fp64_tflops": r.fp64_tflops,
            "fp64_ratio": r.fp64_ratio, "fp64_ratio_label": r.fp64_ratio_label,
            "price_usd": r.price_usd, "power_watts": r.power_watts,
            "fp64_gflops_per_dollar": r.fp64_gflops_per_dollar,
            "sm60_note": r.sm60_note,
        }
        for r in annotated
    ]
    priceperf_csv = write_csv(pp_rows, config.PATHS.phase3_priceperf_csv)
    registry_table = format_registry_table(annotated)

    return Phase3Result(
        latency_csv=latency_csv, envelope_csv=envelope_csv, priceperf_csv=priceperf_csv,
        registry_table_md=registry_table,
    )


__all__ = ["Phase3Result", "run"]
