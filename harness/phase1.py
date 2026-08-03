"""Phase 1: synthetic Gramian study (the core result).

Factorial over (constructor, m, n, target kappa, seed, formation arm, solve
backend, aggregator). Every correctness metric is computed from ``G_star`` and
the weight vector alone via :mod:`harness.gramian.identity`, in fp64. Results
are *binned by the measured condition number* of ``G_star``, never by the
target kappa.

The one cell that must survive any pruning (brief mandate): the (A) vs (B) vs
(C) contrast for UPGrad at m=256, n=1e6, across the full certified kappa sweep.
``--quick`` runs a minutes-scale subset end to end.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch

from harness import config
from harness.csvlog import write_csv
from harness.dtype_utils import to_dtype, FP32, FP64
from harness.formation import FormationArm, arm_D_available, form_gramian
from harness.gramian.constructors import (
    ConstructedJacobian,
    recipe1_spectrum_exact,
    recipe2_conflict_explicit,
)
from harness.gramian.identity import (
    angular_error_deg,
    compute_metrics,
    relative_weight_error,
)
from harness.gramian.reference import build_reference
from harness.weighting.aligned_mtl_fp import aligned_mtl_weighting
from harness.weighting.mgda_fp import mgda_weighting
from harness.weighting.upgrad_fp import upgrad_weighting, SolveBackend as UPGradSolve


@dataclass(frozen=True)
class Phase1Result:
    csv: Path
    ci_csv: Path
    figures: tuple[Path, ...]
    n_rows: int


# ---------------------------------------------------------------------------
# Aggregator dispatch
# ---------------------------------------------------------------------------

def _solve_weights(aggregator: str, G: torch.Tensor, solve: str) -> torch.Tensor:
    """Dispatch to the dtype-parametrized weighting for one aggregator."""
    if aggregator == "upgrad":
        return upgrad_weighting(G, solve=solve)  # type: ignore[arg-type]
    if aggregator == "alignedmtl":
        return aligned_mtl_weighting(G, solve=solve)  # type: ignore[arg-type]
    if aggregator == "mgda":
        return mgda_weighting(G, solve=solve)  # type: ignore[arg-type]
    raise ValueError(f"Unknown aggregator {aggregator!r}")


# ---------------------------------------------------------------------------
# Single cell
# ---------------------------------------------------------------------------

def _run_cell(
    *,
    constructed: ConstructedJacobian,
    arm: FormationArm,
    solve: str,
    aggregator: str,
    n_chunks: int,
    device: torch.device,
) -> dict:
    """Run one (formation arm x solve x aggregator) cell on a fixed Jacobian.

    Returns a dict row for the CSV. The ground-truth weights come from arm (C)
    + fp64 solve, computed once per Jacobian by the caller and passed via the
    constructed object's reference (we recompute the ground-truth weights here
    to keep the cell self-contained, but the caller caches G_star).
    """
    # 1. Form the Gramian per the arm. Arms A/A' operate on fp32 J; B/C upcast.
    if arm in ("A", "A_prime", "B"):
        J_work = constructed.J.to(dtype=to_dtype(FP32), device=device)
    else:
        J_work = constructed.J.to(device=device)
    G_arm = form_gramian(arm, J_work, n_chunks=n_chunks)

    # 2. Solve weights with this arm's Gramian and the requested solve precision.
    w = _solve_weights(aggregator, G_arm, solve)

    # 3. Ground-truth weights: arm (C) formation + fp64 solve. (Phase 0 found
    #    UPGrad's solve is already fp64-CPU; we still use the fp64 solve label
    #    uniformly across aggregators for the ground-truth.)
    G_star = constructed.G_star.to(device=device)
    ground_truth_solve = "fp64-cpu" if aggregator == "upgrad" else "fp64-gpu"
    w_star = _solve_weights(aggregator, G_star, ground_truth_solve)

    # 4. Metrics evaluated in fp64 against G_star via the identity. Upcast the
    #    weight vectors to fp64 and co-locate on the reference device before the
    #    strict-fp64 helpers: the brief mandates *evaluating* metrics in fp64
    #    regardless of the arm's solve dtype. Solves like fp64-cpu return CPU
    #    tensors, so move them onto G_star's device to avoid mixed-device errors.
    ref_device = G_star.device
    w64 = w.to(ref_device, dtype=torch.float64)
    w_star64 = w_star.to(ref_device, dtype=torch.float64)
    metrics = compute_metrics(G_star, w64)
    rel_w_err = relative_weight_error(w64, w_star64)
    ang_err = angular_error_deg(G_star, w64, w_star64)

    return {
        "measured_kappa": constructed.measured_kappa,
        "target_kappa": constructed.target_kappa if constructed.target_kappa is not None else float("nan"),
        "m": int(G_arm.shape[0]),
        "n": int(constructed.J.shape[1]),
        "formation_arm": arm,
        "solve": solve,
        "aggregator": aggregator,
        "n_chunks": n_chunks,
        "violation_rate_tau0": metrics.violation_rate_tau0,
        "violation_rate_tau1e6": metrics.violation_rate_tau1e6,
        "max_normalized_violation": metrics.max_normalized_violation,
        "relative_weight_error": rel_w_err,
        "angular_error_deg": ang_err,
        "solver_failed": 0,  # populated by try/except in the driver
    }


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run(
    *,
    grids: config.Grids,
    aggregators: tuple[str, ...] = ("upgrad",),
    fp16_arm: bool = False,
    seed: int = config.MASTER_SEED,
    recipe: str = "recipe1",
    device: torch.device | str | None = None,
) -> Phase1Result:
    """Run the Phase 1 factorial and write the CSV + figures.

    Args:
        grids: pruned sweep grids (see :func:`harness.config.grids_for`).
        aggregators: subset of {upgrad, alignedmtl, mgda}.
        fp16_arm: add the fp16 + loss-scale arm.
        seed: master seed.
        recipe: "recipe1" (spectrum-exact) or "recipe2" (conflict-explicit).
        device: where to run. Defaults to CUDA if available else CPU.
    """
    device = torch.device(device) if device is not None else (
        torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    )

    formation_arms: tuple[FormationArm, ...] = ("A", "A_prime", "B", "C")
    if device.type == "cuda":
        d_ok, _ = arm_D_available(device)
        if d_ok:
            formation_arms = formation_arms + ("D",)

    # Solve backends. Phase 0 found UPGrad's solve is already fp64-CPU; the
    # *formation* dtype is the correctness contrast, so we keep solve backends
    # focused: fp64-cpu (current for UPGrad) and fp32-gpu/fp64-gpu (proposed).
    solve_backends = ("fp64-cpu", "fp64-gpu", "fp32-gpu")

    rows: list[dict] = []
    n_chunks_default = config.CHUNK_COUNTS[1]  # 64; the autogram-granularity middle

    for m in grids.m:
        for n in grids.n:
            exact = n <= int(1e6)  # exact Cholesky+QR infeasible at 1e7
            n_seeds = grids.seeds_small if n <= int(1e5) else grids.seeds_large
            for kappa in grids.kappa:
                for trial in range(n_seeds):
                    cell_seed = seed + 1000 * trial + hash((m, n, kappa)) % 1000
                    if recipe == "recipe1":
                        constructed = recipe1_spectrum_exact(
                            m=m, n=n, kappa=kappa, seed=cell_seed, device=device, exact=exact,
                            n_chunks=n_chunks_default,
                        )
                    elif recipe == "recipe2":
                        constructed = recipe2_conflict_explicit(
                            m=m, n=n, conflict_fraction=0.5, residual_decay=0.1,
                            seed=cell_seed, device=device, n_chunks=n_chunks_default,
                        )
                    else:
                        raise ValueError(f"Unknown recipe {recipe!r}")
                    for agg in aggregators:
                        for arm in formation_arms:
                            for solve in solve_backends:
                                try:
                                    row = _run_cell(
                                        constructed=constructed,
                                        arm=arm,
                                        solve=solve,
                                        aggregator=agg,
                                        n_chunks=n_chunks_default,
                                        device=device,
                                    )
                                except Exception as e:  # noqa: BLE001
                                    row = {
                                        "measured_kappa": constructed.measured_kappa,
                                        "target_kappa": constructed.target_kappa or float("nan"),
                                        "m": m, "n": n,
                                        "formation_arm": arm, "solve": solve,
                                        "aggregator": agg, "n_chunks": n_chunks_default,
                                        "violation_rate_tau0": float("nan"),
                                        "violation_rate_tau1e6": float("nan"),
                                        "max_normalized_violation": float("nan"),
                                        "relative_weight_error": float("nan"),
                                        "angular_error_deg": float("nan"),
                                        "solver_failed": 1,
                                    }
                                    print(f"[phase1] cell failed (m={m},n={n},kappa={kappa:.0e},"
                                          f"arm={arm},solve={solve},agg={agg}): {e}")
                                rows.append(row)

    # Write the per-cell CSV.
    csv_path = write_csv(rows, config.PATHS.phase1_csv)

    # Bootstrap CIs by (kappa-bin, arm, solve, agg).
    ci_rows = _bootstrap_cis(rows)
    ci_path = write_csv(ci_rows, config.PATHS.phase1_ci_csv)

    # Plots.
    from harness import plotting

    figures = plotting.plot_phase1(rows, ci_rows)

    return Phase1Result(csv=csv_path, ci_csv=ci_path, figures=figures, n_rows=len(rows))


# ---------------------------------------------------------------------------
# Bootstrap CIs
# ---------------------------------------------------------------------------

def _kappa_bin(kappa: float) -> str:
    """Bin measured kappa by power of 10 (e.g. 1e6 -> '1e6'). NaN -> 'nan'."""
    if kappa != kappa:  # NaN
        return "nan"
    e = int(round(math.log10(max(kappa, 1.0))))
    return f"1e{e}"


def _bootstrap_cis(rows: list[dict]) -> list[dict]:
    """Aggregate rows by (kappa_bin, m, formation_arm, solve, aggregator) and
    bootstrap 95% CIs for violation_rate_tau0 and relative_weight_error."""
    import random
    from collections import defaultdict

    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        key = (_kappa_bin(r["measured_kappa"]), r["m"], r["formation_arm"], r["solve"], r["aggregator"])
        groups[key].append(r)

    out: list[dict] = []
    rng = random.Random(config.MASTER_SEED)
    for (kbin, m, arm, solve, agg), members in groups.items():
        for metric in ("violation_rate_tau0", "relative_weight_error"):
            vals = [x[metric] for x in members if x[metric] == x[metric]]  # drop NaN
            if not vals:
                continue
            mean = sum(vals) / len(vals)
            # Bootstrap.
            boots = []
            for _ in range(config.BOOTSTRAP_RESAMPLES):
                sample = [vals[rng.randrange(len(vals))] for _ in range(len(vals))]
                boots.append(sum(sample) / len(sample))
            boots.sort()
            lo = boots[int(0.025 * len(boots))]
            hi = boots[int(0.975 * len(boots))]
            out.append({
                "kappa_bin": kbin,
                "m": m,
                "formation_arm": arm,
                "solve": solve,
                "aggregator": agg,
                "metric": metric,
                "n": len(vals),
                "mean": mean,
                "ci_lo": lo,
                "ci_hi": hi,
            })
    return out


__all__ = ["Phase1Result", "run"]
