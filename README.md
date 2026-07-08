# torchjd-fp64-bench

Benchmark harness for a proposed TorchJD feature: optional dtype and device
targeting for Gramian accumulation and the aggregator weighting solve, so both
can run in FP64 — either on the main GPU or on a cheap high-FP64-ratio sidecar
GPU (Tesla P100, V100, both 1:2 FP64).

Two hypotheses under test:

- **H1 (correctness):** in the near-singular, conflicting-gradient regime that
  Jacobian-descent aggregators exist to handle, forming the Gramian and/or
  solving the weighting in FP32 breaks UPGrad's non-conflict guarantee, while
  FP64 holds it.
- **H2 (economics):** on 1:2 FP64 hardware the FP64 path costs little wall
  clock inside a practical (n, B) envelope, and measured FP64 GFLOPS per dollar
  on salvage Pascal/Volta dominates consumer silicon by orders of magnitude.

The harness is built to **falsify** both. Kill criteria (K1/K2/K3) are wired
into the report; negative results are reported prominently, not buried.

## Build matrix (Mac-author + host-run)

This subproject mirrors the `nbd-vram` convention: authored and unit-tested on
macOS, CUDA phases run on the Linux + CUDA host.

| | Mac (author) | CUDA host (`ssh gpu`) |
|---|---|---|
| **Role** | Scaffold, Phase 0 introspection, fp64 reimpl validation, pytest smoke | Phases 1–3 (GEMM, FP64, sidecar, timing) |
| **torch** | 2.4.1 CPU/MPS (no CUDA) | cu126 wheel (P100 sm_60 requires cu126; cu128/cu129 dropped Pascal) |
| **torchjd** | `torchjd[quadprog_projector]` | same |
| **Phases** | `phase0`, `pytest` | `phase1`, `phase2`, `phase3`, `report` |

### Setup (Mac)

```bash
cd torchjd-fp64-bench
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"
python -m harness phase0          # CPU-only introspection + reimpl validation
pytest -q                         # 20 tests, <30s
```

### Setup + run (host)

```bash
# From the Mac, deploy to the host (mirrors nbd-vram/scripts/deploy.sh):
P100_HOST=gpu P100_USER=kearm scripts/deploy.sh

# Then run phases on the host:
P100_HOST=gpu scripts/run_remote.sh phase1 --quick
P100_HOST=gpu scripts/run_remote.sh phase1          # full sweep (~2 GPU-h)
P100_HOST=gpu scripts/run_remote.sh phase2 --dataset fashionmnist --batch 256
P100_HOST=gpu scripts/run_remote.sh phase3 --sidecar cuda:1 --price "P100=30" --price "RTX3090=700"
P100_HOST=gpu scripts/run_remote.sh report
```

Or directly on the host:

```bash
python -m harness phase0
python -m harness phase1 --quick, then python -m harness phase1
python -m harness phase2 --dataset fashionmnist --batch 256
python -m harness phase3 --sidecar cuda:1 --price "P100=30" --price "RTX3090=700"
python -m harness report
```

## What each phase does

- **`phase0`** — Introspects the installed torchjd (source of truth), confirms
  UPGrad's solve already runs in numpy float64 on CPU via qpsolvers (relocating
  the correctness claim to Gramian formation), validates the fp64
  reimplementations against torchjd to 1e-10 rel. CPU-only; blocking.
- **`phase1`** — Synthetic Gramian factorial: formation arms (A/A'/B/C/D) ×
  solve dtypes × aggregators, binned by *measured* condition number. The core
  result. The decisive contrast is (B) vs (C).
- **`phase2`** — Real IWRM run on FashionMNIST/CIFAR with a small convnet;
  per-step weight divergence + two training arms (fp32 vs fp64 weights).
- **`phase3`** — Placement & wall clock: the (n, B) envelope where each fp64
  placement adds <10% to step time, plus the price-performance table.
- **`report`** — Assembles `results/report.md` with K1/K2/K3 verdicts and one
  paragraph per hypothesis.

## Layout

```
torchjd-fp64-bench/
  pyproject.toml            setuptools + click (mirrors agent-trace-share)
  harness/
    cli.py                  phase0/phase1/phase2/phase3/report, all --quick
    config.py               seeds, kappa grid, m/n grids, paths
    dtype_utils.py          assert_dtype at boundaries — no silent casts
    formation.py            arms A/A'/B/C/D
    gramian/
      constructors.py       recipe1 spectrum-exact, recipe2 conflict-explicit
      reference.py          certified fp64 G_star + mpmath cross-check
      identity.py           metrics from G_star + weights, no J rematerialization
    weighting/
      upgrad_fp.py          dtype/device-parametrized UPGrad (FISTA + quadprog)
      aligned_mtl_fp.py     dtype/device-parametrized AlignedMTL (eigh)
      mgda_fp.py            dtype/device-parametrized MGDA (Frank-Wolfe)
      validate.py           1e-10 rel validation vs torchjd
    phase0.py ... phase3.py, report.py, plotting.py
    device_registry.py      CUDA enumerate + GEMM microbench + sm_60 check
    cuda_timing.py          CUDA-event timing with correct sync
  tests/                    20 tests (gramian, weighting, smoke)
  scripts/                  deploy.sh, run_remote.sh
  results/                  CSVs, figures, report.md, DEVIATIONS.md (gitignored)
```

## Deviations from the brief

See `results/DEVIATIONS.md` for the full list, including: (1) torchjd 0.17's
autogram sums Jacobians before forming G (no per-layer partial Gramians); (2)
Phase 2 uses module hooks rather than engine extension points; (3) arm D is
runtime-probed and skipped on consumer Blackwell (sm_120).

## Status

- ✅ Package scaffold, CLI, dtype guards, deploy scripts.
- ✅ Math core (identity metrics, mpmath-certified reference, both constructors).
- ✅ Weighting reimplementations, validated to 1e-10 vs torchjd.
- ✅ Phase 0 introspection (CONFIRMED: UPGrad solve is fp64-CPU; correctness
  relocates to Gramian formation).
- ✅ Phases 1–3 + report assembler; `--quick` runs end-to-end in ~20s on Mac.
- ⏳ **Host run pending**: the full Phase 1 sweep at n ∈ {1e6, 1e7}, kappa up to
  1e12+, Phase 2 multi-seed training, Phase 3 multi-GPU placement. The quick-mode
  report verdicts are explicitly marked PROVISIONAL until these complete.
