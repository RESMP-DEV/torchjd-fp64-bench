# Phase 0: torchjd introspection and fp64 reimplementation validation

Installed package: **torchjd 0.17.0** at `/Users/kearm/ZCodeProject/torchjd-fp64-bench/.venv/lib/python3.12/site-packages/torchjd/__init__.py`.

## (a) Aggregator / Weighting API surface and the autogram engine

The library cleanly separates *aggregation* (produces an aggregated gradient
from a Jacobian matrix) from *weighting* (produces a length-m weight vector from
a Gramian). For the Gramian-based path that this harness studies, only the
weighting matters:

- `Weighting.__call__ (torchjd/aggregation/_weighting_bases.py:30)` — `Weighting.__call__(stat)`: the abstract entry point.
- `_GramianWeighting.__call__ (torchjd/aggregation/_weighting_bases.py:71)` — `_GramianWeighting.__call__(gramian)`: the
  Gramian-flavored specialization. UPGrad, AlignedMTL, and MGDA all consume the
  Gramian through this interface.

The autogram engine entry point is `Engine.compute_gramian (torchjd/autogram/_engine.py:244)`
(`Engine.compute_gramian(losses)`). Internally:

- `GramianComputer (torchjd/autogram/_gramian_computer.py:12)` (`JacobianBasedGramiansComputerWithCrossTerms`) is the
  stateful computer. **Deviation from the brief's mental model, documented
  honestly**: torchjd 0.17.0 does *not* form per-layer partial Gramians and
  accumulate them. Instead it **sums the per-parameter Jacobians first**
  (`summed_jacobian += jacobian_matrix`) and calls `compute_gramian` **once** on
  the full summed Jacobian, only at the end.
- `GramianAccumulator.accumulate_gramian (torchjd/autogram/_gramian_accumulator.py:19)` (`GramianAccumulator.accumulate_gramian`) then adds
  the resulting Gramian into a running `PSDMatrix` accumulator with `add_`.
- `compute_gramian (torchjd/_linalg/_gramian.py:29)` is the formation kernel: `matrix @ matrix.T` (or
  `tensordot`), in **whatever dtype and device the Jacobian tensor carries** —
  i.e. the dtype backward emitted (fp32 in typical training) on the device the
  autograd graph lives on.

**Extension/hook points** for injecting an fp64 formation path: (i) the
`projector=` argument to `UPGrad`/`UPGradWeighting` lets you swap the
dual-cone projector (but this is the *solve*, not formation); (ii) subclassing
`GramianComputer` is the intended formation extension point; (iii) absent a
public formation hook, Phase 2 falls back to **module hooks** that recompute
chunk products in fp64 alongside the library's own Gramian.

## (b) UPGrad's weighting solve — CONFIRMED fp64 on CPU

The QP UPGrad solves (Proposition 1 of the Jacobian Descent paper), per
`UPGradWeighting.forward (torchjd/aggregation/_upgrad.py:35)`:

    U = diag(pref_weights(G))            # default pref = uniform 1/m
    W = projector(U, G)                  # one QP per preference vector
    return sum(W, dim=1)

The projector is `QuadprogProjector.__call__ (torchjd/_linalg/_dual_cone.py:105)` (`QuadprogProjector`), which at
`_to_array (torchjd/_linalg/_dual_cone.py:127)` converts the Gramian to a numpy array via:

    tensor.cpu().detach().numpy().astype(numpy.float64)

and at `QuadprogProjector._project_weight_vector (torchjd/_linalg/_dual_cone.py:116)` calls `solve_qp(G, zeros, -I, -u, solver="quadprog")` —
**numpy float64 on CPU**. The result is cast back to the Gramian's dtype/device
at the end of `QuadprogProjector.__call__`.

**Verdict: solve_already_fp64_cpu = `True`.** The QP solve
that produces UPGrad's weights already runs in float64 on CPU. The *only*
dtype-exposed steps for UPGrad are therefore (1) Gramian **formation** (in the
Jacobian's dtype) and (2) the `normalize`/`regularize` pre-solve torch ops (also
in the Gramian's dtype).

**Consequence for the harness (relabeling, per the brief's instruction):** the
correctness claim relocates to Gramian formation. Phase 1's arms are labeled:

- **"current behavior"** = fp32 Gramian formed on GPU → fp64 numpy solve on CPU.
  This is what torchjd 0.17.0 does today.
- **"proposed"** = fp64 Gramian formed on GPU → fp64 solve on GPU (the
  latency feature) OR fp64 solve on CPU (the current solve, but now fed a
  correct Gramian).

The fp32-vs-fp64 *solve* contrast for UPGrad becomes a **latency** question
(CPU round-trip cost), not a correctness question. The correctness contrast is
**formation dtype** (arm A vs B vs C).

## (c) AlignedMTL's eigendecomposition — dtype-native, the genuinely fragile path

`AlignedMTLWeighting.forward (torchjd/aggregation/_aligned_mtl.py:42)` builds the balance transformation `B` via
`AlignedMTLWeighting._compute_balance_transformation (torchjd/aggregation/_aligned_mtl.py:58)`, which calls `torch.linalg.eigh(M, UPLO="U")` **directly** —
pure torch, no numpy, no CPU round-trip. dtype = `native (inherits Gramian dtype via torch.linalg.eigh)`; device =
`native (inherits Gramian device)`.

Unlike UPGrad, **AlignedMTL has no implicit fp64 safety net**. Its
eigendecomposition runs in whatever dtype the Gramian arrives in. This makes
AlignedMTL the most dtype-exposed of the three weightings studied, and the one
where an fp32-vs-fp64 *solve* contrast is a genuine correctness question (not
just latency). Phase 1 reports eigh anomalies (negative eigenvalues,
non-convergence, renormalization events) for AlignedMTL alongside the cone
metrics.

## Reimplementation validation (brief mandate: 1e-10 relative)

The fp64 reimplementations in `harness.weighting` are validated against torchjd's
own weightings on random well-conditioned Gramians:

| aggregator | max rel err | trials | rtol | passed |
|---|---|---|---|---|
| upgrad | 2.837e-16 | 15 | 1e-10 | yes |
| alignedmtl | 4.661e-16 | 15 | 1e-10 | yes |
| mgda | 0.000e+00 | 15 | 1e-10 | yes |

**Overall: max rel err = `4.661e-16`, passed = `True`**
(rtol = 1e-10).

The UPGrad fp64-cpu arm uses qpsolvers exactly as torchjd does, so the match is
expected at machine precision. The torch-native FISTA solver (used for the
fp32-gpu / fp64-gpu arms in Phase 1) is *not* asserted to match quadprog — its
drift in fp32 is precisely what Phase 1 measures.
