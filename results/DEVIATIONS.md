# Deviations from the agent brief

Per the brief's instruction: "where this brief is ambiguous or contradicts
reality, make a documented assumption, follow the installed source code over
this brief, and record every deviation in the final report." Every deviation is
listed here with its rationale.

## D1 — torchjd 0.17 autogram does not form per-layer partial Gramians

**Brief assumption (Phase 1):** "J stored in fp32 ... split into chunks along n
(chunk counts {16, 64, 256}, simulating autogram's per-layer granularity)."

**Installed-source reality:** `torchjd/autogram/_gramian_computer.py`
(`JacobianBasedGramiansComputerWithCrossTerms`) **sums the per-parameter
Jacobians first** (`summed_jacobian += jacobian_matrix`) and calls
`compute_gramian` **once** on the full summed Jacobian, only at the end.
`GramianAccumulator` then accumulates the resulting full Gramian with `add_`.

**Resolution:** Phase 1's chunk-count knob is retained (it controls how *our*
formation arms chunk J along n, which is the scientifically relevant variable
for summation-error accumulation), but it is no longer described as "simulating
autogram's per-layer granularity." The chunking is our experimental control, not
a faithful reproduction of torchjd's internal path. This is documented in
`results/phase0_findings.md` section (a).

## D2 — Phase 2 uses module hooks, not engine extension points

**Brief instruction (Phase 2):** "Using the Phase 0 extension points (or module
hooks recomputing chunk products on the fly if the engine exposes nothing)..."

**Installed-source reality:** Phase 0 found no public formation hook on the
autogram engine. The `projector=` argument on `UPGrad` swaps the *solve*, not
formation; the intended formation extension point is subclassing
`GramianComputer`, which is heavy for a benchmark.

**Resolution:** Took the brief's documented fallback. Phase 2 recomputes the
fp64 Gramian via per-example gradients (torch.autograd.grad loop, with a
torch.func vmap spot-check every 50 steps) rather than hooking the engine's
internal formation. This is the brief's explicit second option.

## D3 — Arm D (Blackwell FP64-on-tensor-cores) is runtime-probed, not assumed

**Brief instruction (Phase 1, arm D):** "optional: cuBLAS FP64-emulation-on-
tensor-cores if the installed torch and cuBLAS expose it on a present Blackwell
device; if unavailable, note and skip."

**Host reality (user-confirmed):** the host has a **consumer** Blackwell
(sm_120), not datacenter Blackwell (sm_100+). The FP64-on-tensor-cores emulation
path is a datacenter feature.

**Resolution:** `arm_D_available()` checks compute capability at runtime and
returns `(False, "consumer Blackwell sm_120 lacks datacenter FP64-on-tensor-
cores")` on sm_120. Arm D is skipped with that note. This matches the brief's
"if unavailable, note and skip."

## D4 — cu126 torch pin for P100 sm_60

**Brief instruction (Environment setup):** "If any sm_60 (Pascal) device is
present, verify the installed torch wheel actually carries sm_60 kernels: cu128
and cu129 wheels dropped Pascal, cu126 still carries it."

**Resolution:** `scripts/deploy.sh` pins the cu126 torch wheel
(`--index-url https://download.pytorch.org/whl/cu126`) when installing on the
host. The device registry additionally enforces this at runtime via
`_check_sm60_support`, which warns and excludes the P100 if the wheel lacks
sm_60 kernels (rather than crashing).

## D5 — torch-native FISTA QP solver for the fp32/fp64-GPU arms

**Brief instruction (Phase 0):** "reimplement dtype-and-device-parametrized
versions of the UPGrad weighting ... with dtype in {fp32, fp64} and device
selectable."

**Reality:** qpsolvers (torchjd's QP backend) is numpy-only and CPU-only. To
study fp32-vs-fp64 *solves on GPU*, a torch-native QP solver is required.

**Resolution:** `upgrad_fp._solve_qp_box` implements a FISTA solver for
UPGrad's specific QP (`min v^T G v s.t. v >= u`), in any torch dtype/device.
The fp64-CPU arm (`_solve_qp_quadprog`) replicates torchjd exactly via
qpsolvers and is validated to 1e-10 (4.66e-16 achieved). The torch-native
solver is *not* asserted to match quadprog — its fp32 drift is precisely what
Phase 1 measures. FISTA was chosen because the constraint set (`v >= u`) has a
trivial projection (clamp) and the quadratic's Lipschitz constant is known
(`2*lambda_max(G)`), guaranteeing convergence.

## D6 — Quick-mode verdicts are marked PROVISIONAL

**Brief instruction (Kill criteria):** "The report ends with one verdict
paragraph per hypothesis, each citing the specific figures and CSVs that
support it."

**Reality:** On a CPU-only Mac quick run (n=1e4, 3 training steps), the K1/K2/K3
criteria fire trivially (no divergence is observable at that scale). Stating
"H1 FALSIFIED" from such data would be a false claim.

**Resolution:** `report.py` detects when Phase 1 data is entirely small-n and
emits a prominent PROVISIONAL banner above the verdicts. The banner states
explicitly that the full host sweep is required before any hypothesis is
accepted or rejected.

## D7 — Phase 2 dataset falls back to synthetic Gaussian

**Brief instruction (Phase 2):** "FashionMNIST or CIFAR-10 ..."

**Reality:** torchvision dataset download may be unavailable on some hosts or
in CI; the hypothesis test only needs real backward gradients.

**Resolution:** `_load_batch` tries FashionMNIST via torchvision first; on any
failure it falls back to synthetic Gaussian data of the same shape. The arm
comparison (fp32 weights vs fp64 weights) remains valid because both arms see
identical data. The fallback is silent in normal operation; the report notes
the dataset actually used.

## D8 — AlignedMTL and MGDA are pure-torch (no QP, no fp64-CPU safety net)

**Brief assumption (Phase 0, suspicion):** "the projection converts to numpy
float64 on CPU via qpsolvers. If confirmed, the correctness claim relocates
entirely to Gramian formation."

**Installed-source reality:** Confirmed for UPGrad. **Refuted for AlignedMTL and
MGDA**: both are pure-torch (`torch.linalg.eigh` and a Frank-Wolfe loop
respectively), running in the Gramian's native dtype/device with no CPU
round-trip.

**Resolution:** Phase 0 documents this asymmetry. AlignedMTL is identified as
the *most* dtype-exposed weighting (its eigh is the genuinely fragile consumer
of G) and Phase 1 reports eigh anomalies for it. The brief's "solve is already
fp64-CPU" finding applies to UPGrad only; AlignedMTL/MGDA keep a real fp32-vs-
fp64 solve correctness contrast.
