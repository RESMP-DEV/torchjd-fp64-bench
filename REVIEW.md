<!-- openrabbit:review-template v1 -->
# Review rules for RESMP-DEV/torchjd-fp64-bench

## What matters

- The harness exists to falsify H1 and H2; kill criteria K1/K2/K3 stay wired into the report.
- `assert_dtype` at boundaries allows no silent casts.
- The reference Gramian is certified FP64 with an mpmath cross-check, and reimplementations validate against torchjd to 1e-10 relative.
- Quick-mode report verdicts are provisional until the host phases complete.
- Changes preserve the mathematical objective, units, constraints, boundary conditions, and deterministic seed flow.

## Blocking

- A change that reports a quick-mode verdict without marking it provisional.
- A change that removes a kill criterion K1, K2, or K3 from the report.
- A change that adds a silent dtype cast instead of `assert_dtype` at a boundary.
- A change that claims FP64 correctness without the 1e-10 validation against torchjd.
- A change that reports CUDA timings without CUDA-event synchronization.

## Accepted

- The Mac author and unit-test split from the Linux CUDA host is the build matrix.
- Arm D is runtime-probed and skipped on consumer Blackwell (sm_120), documented in `results/DEVIATIONS.md`.
- Phase 0 confirms UPGrad's solve already runs in numpy float64 on CPU, relocating the correctness claim to Gramian formation.

## Severity calibration

- **critical:** Data loss, a credential or private data leaking, a guard bypassed.
- **high:** A contract the repository depends on is broken.
- **medium:** A real gap that does not break the contract: a missing test, a missing co-change.
- **low:** Clarity and maintainability with no behavioral defect.

## Verification

- `pytest -q` passes on the change (20 tests, under 30s).
- `python -m harness phase0` passes on the change.
- `P100_HOST=gpu scripts/run_remote.sh phase1 --quick` passes on the CUDA host.
- A report change records K1/K2/K3 verdicts and marks quick-mode results provisional.
