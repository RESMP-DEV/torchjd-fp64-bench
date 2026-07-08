"""Central configuration: deterministic seeds, problem grids, output paths.

All experiment knobs live here so phases never hardcode sweep parameters.
The grids below are the *full* sweep; phase modules prune them when ``--quick``
is passed (see :func:`grids_for`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

#: Master seed. Every RNG (torch, numpy, python) is derived from this so runs
#: are reproducible. Logged at the top of every report.
MASTER_SEED: int = 20260707

# ---------------------------------------------------------------------------
# Condition-number sweep
# ---------------------------------------------------------------------------

#: Certified kappa targets. fp64 reference is adequate here (sqrt(n)-scale
#: accumulation keeps eps-sqrt(n) well below the smallest eigenvalue for these
#: condition numbers at n up to 1e6; see reference.validity_boundary).
KAPPA_GRID_CERTIFIED: tuple[float, ...] = (1e2, 1e4, 1e6, 1e8, 1e10, 1e12)

#: Exploratory point beyond the certified range. Results at this kappa are
#: flagged in plots and the report as "beyond-reference-validity".
KAPPA_EXPLORATORY: tuple[float, ...] = (1e14,)

# ---------------------------------------------------------------------------
# Problem sizes
# ---------------------------------------------------------------------------

#: Number of objectives/rows of the Jacobian (m = batch size for IWRM).
M_GRID_DEFAULT: tuple[int, ...] = (16, 256)
M_GRID_FULL: tuple[int, ...] = (4, 16, 256, 512)

#: Number of parameters (columns of the Jacobian).
N_GRID_DEFAULT: tuple[int, ...] = (int(1e5), int(1e6))
N_GRID_TARGETED: tuple[int, ...] = (int(1e7),)  # targeted subset, Gaussian factor

#: Chunk counts along n, simulating autogram's per-layer granularity.
CHUNK_COUNTS: tuple[int, ...] = (16, 64, 256)

#: GEMM microbenchmark shapes (device registry).
MICROBENCH_M: tuple[int, ...] = (128, 512)
MICROBENCH_N_CHUNK: int = 65536
MICROBENCH_WARMUPS: int = 5
MICROBENCH_REPS: int = 20

# ---------------------------------------------------------------------------
# Replication
# ---------------------------------------------------------------------------

#: Seeds per cell. The brief mandates >=20 at n<=1e5 and >=5 at n>=1e6.
SEEDS_DEFAULT_N_SMALL: int = 20  # n <= 1e5
SEEDS_DEFAULT_N_LARGE: int = 5   # n >= 1e6
SEEDS_QUICK: int = 2

#: Bootstrap confidence interval coverage.
BOOTSTRAP_CI_LEVEL: float = 0.95
BOOTSTRAP_RESAMPLES: int = 2000

# ---------------------------------------------------------------------------
# Cone-violation thresholds (tau in the brief's metric definitions)
# ---------------------------------------------------------------------------

VIOLATION_TAU_GRID: tuple[float, ...] = (0.0, 1e-6)

# ---------------------------------------------------------------------------
# Validity tolerances
# ---------------------------------------------------------------------------

#: Relative tolerance for certifying the fp64 reimplementation against torchjd's
#: own output on well-conditioned inputs (brief mandate: 1e-10).
REIMPL_VALIDATION_RTOL: float = 1e-10

#: mpmath certification: compare chunked-fp64 G_star against a 50-decimal-digit
#: reference at small sizes.
MPMATH_WORKDPS: int = 50
MPMATH_CERT_MAX_M: int = 16
MPMATH_CERT_MAX_N: int = int(1e4)

# ---------------------------------------------------------------------------
# Phase 3 / economics
# ---------------------------------------------------------------------------

#: Default prices (USD), overridable via repeated --price "NAME=USD". Always
#: labeled as assumptions in the report. Values are Jul 2026 US used/street
#: market (not MSRP — MSRP is unattainable for the constrained cards); P100 is
#: the salvage-market floor and is left at its long-standing $30. Each entry is
#: an assumption the operator should confirm for their own sourcing.
DEFAULT_PRICES: dict[str, float] = {
    # Salvage Pascal; deliberately untouched per project direction. The wild
    # low is the whole point of the H2 economics story.
    "P100": 30.0,
    # eBay 16GB SXM2 used cluster $142-$280, midpoint ~$170 (Jul 2026).
    "V100 SXM2": 170.0,
    # BestValueGPU tracker reading ~$1050 used (Jul 07 2026), pushed up by
    # sustained 24GB VRAM demand for AI/LLM workloads. Earlier "used $600-$1000"
    # ranges are stale; the tracker is the current signal.
    "RTX 3090": 1050.0,
    # MSRP $1999 but street ~$4000 used / ~$4329 new (Amazon, Jul 2026); the
    # $2000 number is unattainable in practice. Used market slowly stabilizing.
    "RTX 5090": 4000.0,
    # Current Nvidia MSRP $13250 (raised ~55% over the $8565 launch price
    # within a year). Street runs higher still; override via --price for your
    # actual sourcing.
    "RTX Pro 6000 Blackwell": 13250.0,
}

#: Default TDP annotations (watts), overridable via repeated
#: --assume-power-limit "NAME=W". Always labeled as assumptions. The brief is
#: explicit that we never set power limits ourselves, only annotate with what the
#: operator declares; these defaults fill the table when no declaration is given.
DEFAULT_POWER_LIMITS: dict[str, float] = {
    "P100": 250.0,                 # PCIe variant; SXM2 is 300W
    "V100 SXM2": 300.0,
    "RTX 3090": 350.0,             # Founders Edition
    "RTX 5090": 575.0,
    "RTX Pro 6000 Blackwell": 600.0,
}

#: Known-GPU metadata table: maps a canonical card key to its compute capability,
#: native FP64:FP32 ratio (the H2 economics hinge), and a TDP default. The ratio
#: is the *native* (non-emulated) FP64 throughput as a fraction of FP32 —
#: 0.5 means 1:2 (Pascal/Volta datacenter salvage), 0.015625 means 1:64
#: (Turing-and-later consumer + workstation, including Ada/Blackwell consumer).
#: Used by the device registry to label cards in the report even before the host
#: GEMM microbench runs. Vendor specs are banned from the *results*; this table
#: is annotation-only and labeled as assumption.
@dataclass(frozen=True)
class KnownGpu:
    cc: tuple[int, int]
    fp64_ratio: float       # native fp64/fp32 throughput
    fp64_ratio_label: str   # human label, e.g. "1:2"
    tdp_watts: float

KNOWN_GPUS: dict[str, KnownGpu] = {
    "P100": KnownGpu(cc=(6, 0), fp64_ratio=0.5, fp64_ratio_label="1:2", tdp_watts=250.0),
    "V100 SXM2": KnownGpu(cc=(7, 0), fp64_ratio=0.5, fp64_ratio_label="1:2", tdp_watts=300.0),
    "RTX 3090": KnownGpu(cc=(8, 6), fp64_ratio=0.015625, fp64_ratio_label="1:64", tdp_watts=350.0),
    "RTX 5090": KnownGpu(cc=(12, 0), fp64_ratio=0.015625, fp64_ratio_label="1:64", tdp_watts=575.0),
    "RTX Pro 6000 Blackwell": KnownGpu(cc=(12, 0), fp64_ratio=0.015625, fp64_ratio_label="1:64", tdp_watts=600.0),
}

#: Phase 3 placement modes.
PHASE3_BATCH_GRID: tuple[int, ...] = (128, 512)
PHASE3_N_GRID: tuple[int, ...] = (int(1e6), int(1e7))

#: Step-time overhead envelope threshold (the "practical scope" deliverable).
ENVELOPE_OVERHEAD_THRESHOLD: float = 0.10  # +10% to step time

# ---------------------------------------------------------------------------
# Kill criteria constants
# ---------------------------------------------------------------------------

#: K1: arm (B) within this factor of arm (C) on violation rate => FP64 hardware
#: unnecessary. Violation rate has a structural floor so the ratio is meaningful.
K1_FACTOR: float = 2.0
#: K1 weight-error threshold (absolute, relative). Arm C IS the ground truth so
#: its self-error is exactly 0; taking a ratio B/C is degenerate. Instead we
#: check arm B's direct divergence from C against this absolute level. 1e-6
#: relative is the point at which FP64 hardware made no practical difference to
#: the weights — summation error was the culprit, no FP64 hardware needed.
K1_WEIGHT_ERROR_ABS_THRESHOLD: float = 1e-6
#: K2: fp32 violations only at measured kappa >= this => downgrade if real
#: training never reaches the failure regime.
K2_KAPPA_THRESHOLD: float = 1e12

# ---------------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------------

#: Default results directory (relative to cwd). CSVs, figures, the report,
#: and DEVIATIONS.md all land under here.
RESULTS_DIR: Path = Path("results")

#: Names of the CSVs and figures produced by each phase. Centralized so the
#: report builder and tests agree on locations.
@dataclass(frozen=True)
class Paths:
    results_dir: Path = RESULTS_DIR
    phase0_findings: Path = RESULTS_DIR / "phase0_findings.md"
    phase1_csv: Path = RESULTS_DIR / "phase1_gramian_study.csv"
    phase1_ci_csv: Path = RESULTS_DIR / "phase1_gramian_study_ci.csv"
    phase2_step_csv: Path = RESULTS_DIR / "phase2_per_step.csv"
    phase2_traj_csv: Path = RESULTS_DIR / "phase2_trajectories.csv"
    phase2_spot_csv: Path = RESULTS_DIR / "phase2_spot_checks.csv"
    phase3_latency_csv: Path = RESULTS_DIR / "phase3_latency.csv"
    phase3_envelope_csv: Path = RESULTS_DIR / "phase3_envelope.csv"
    phase3_priceperf_csv: Path = RESULTS_DIR / "phase3_priceperf.csv"
    deviations: Path = RESULTS_DIR / "DEVIATIONS.md"
    report: Path = RESULTS_DIR / "report.md"
    figs_dir: Path = RESULTS_DIR / "figures"


PATHS = Paths()


# ---------------------------------------------------------------------------
# Grid selection per mode
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Grids:
    """A pruned set of sweep grids for one run."""

    kappa: tuple[float, ...]
    m: tuple[int, ...]
    n: tuple[int, ...]
    seeds_small: int
    seeds_large: int


def grids_for(quick: bool, full: bool = False) -> Grids:
    """Return the sweep grids for the requested mode.

    - ``quick``: minutes end-to-end; tiny grids, few seeds. Used to shake out
      plumbing before the real run.
    - default: the brief's default grid (~2 GPU-hours).
    - ``full``: the complete grid including m in {4,512} and n=1e7.
    """
    if quick:
        return Grids(
            kappa=(1e2, 1e8),
            m=(16,),
            n=(int(1e4),),
            seeds_small=SEEDS_QUICK,
            seeds_large=SEEDS_QUICK,
        )
    kappa = KAPPA_GRID_CERTIFIED + KAPPA_EXPLORATORY
    if full:
        return Grids(
            kappa=kappa,
            m=M_GRID_FULL,
            n=N_GRID_DEFAULT + N_GRID_TARGETED,
            seeds_small=SEEDS_DEFAULT_N_SMALL,
            seeds_large=SEEDS_DEFAULT_N_LARGE,
        )
    return Grids(
        kappa=kappa,
        m=M_GRID_DEFAULT,
        n=N_GRID_DEFAULT,
        seeds_small=SEEDS_DEFAULT_N_SMALL,
        seeds_large=SEEDS_DEFAULT_N_LARGE,
    )


def ensure_results_dir() -> Path:
    """Create the results directory tree and return it."""
    PATHS.figs_dir.mkdir(parents=True, exist_ok=True)
    return PATHS.results_dir


__all__ = [
    "MASTER_SEED",
    "KAPPA_GRID_CERTIFIED",
    "KAPPA_EXPLORATORY",
    "M_GRID_DEFAULT",
    "M_GRID_FULL",
    "N_GRID_DEFAULT",
    "N_GRID_TARGETED",
    "CHUNK_COUNTS",
    "MICROBENCH_M",
    "MICROBENCH_N_CHUNK",
    "MICROBENCH_WARMUPS",
    "MICROBENCH_REPS",
    "SEEDS_DEFAULT_N_SMALL",
    "SEEDS_DEFAULT_N_LARGE",
    "SEEDS_QUICK",
    "BOOTSTRAP_CI_LEVEL",
    "BOOTSTRAP_RESAMPLES",
    "VIOLATION_TAU_GRID",
    "REIMPL_VALIDATION_RTOL",
    "MPMATH_WORKDPS",
    "MPMATH_CERT_MAX_M",
    "MPMATH_CERT_MAX_N",
    "DEFAULT_PRICES",
    "DEFAULT_POWER_LIMITS",
    "KnownGpu",
    "KNOWN_GPUS",
    "PHASE3_BATCH_GRID",
    "PHASE3_N_GRID",
    "ENVELOPE_OVERHEAD_THRESHOLD",
    "K1_FACTOR",
    "K1_WEIGHT_ERROR_ABS_THRESHOLD",
    "K2_KAPPA_THRESHOLD",
    "PATHS",
    "Paths",
    "Grids",
    "grids_for",
    "ensure_results_dir",
]
