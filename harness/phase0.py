"""Phase 0: introspection of the installed torchjd (blocking) + reimpl validation.

This is the gating phase. Before any experiment code is frozen, we document:

  (a) The aggregator vs Weighting API surface; the autogram engine entry points;
      where per-parameter Jacobians are summed and the Gramian formed, in which
      dtype, on which device; what extension/hook points exist.
  (b) The exact QP UPGrad's weighting solves, which backend solves it, and the
      dtype + device of the solve. Working suspicion: the projection converts to
      numpy float64 on CPU via qpsolvers. If confirmed, the correctness claim
      relocates to Gramian formation and the FP64-GPU-resident solve becomes a
      latency feature.
  (c) AlignedMTL's eigendecomposition dtype and device.

Then validate the fp64 reimplementations against torchjd to 1e-10 rel and write
results/phase0_findings.md (the first section of the final report).

The introspection is done *programmatically* against the installed package, so
the file:line references stay correct if the version changes. The findings are
captured in a :class:`Phase0Findings` dataclass consumed by Phases 1-3.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from pathlib import Path

import torch

from harness import config
from harness.weighting.validate import validate_all


# ---------------------------------------------------------------------------
# Programmatic introspection
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SourceRef:
    """A file:line reference into the installed torchjd package."""

    symbol: str
    file: str
    line: int

    def __str__(self) -> str:
        return f"{self.symbol} ({self.file}:{self.line})"


def _src_ref(obj: object, name: str | None = None) -> SourceRef:
    """Build a SourceRef for an arbitrary object via inspect.

    File paths are shortened to be relative to the torchjd package root for
    readability in the report (full paths are noisy in a venv).
    """
    try:
        file = inspect.getsourcefile(obj) or inspect.getfile(obj)
        _, line = inspect.getsourcelines(obj)
    except (TypeError, OSError):
        return SourceRef(name or repr(obj), "<unknown>", 0)
    # Shorten: show as torchjd/<rel_path> rather than the full venv path.
    import torchjd

    pkg_root = str(Path(torchjd.__file__).resolve().parent)
    file_rel = str(Path(file).resolve())
    if file_rel.startswith(pkg_root):
        parent = Path(torchjd.__file__).resolve().parent.parent
        file_rel = str(Path(file).resolve().relative_to(parent))
    return SourceRef(name or getattr(obj, "__name__", "?"), file_rel, line)


@dataclass(frozen=True)
class Phase0Findings:
    """Frozen findings consumed by Phases 1-3.

    ``solve_already_fp64_cpu`` is the load-bearing boolean: if True, UPGrad's QP
    solve already runs in numpy float64 on CPU, so the correctness claim
    relocates to Gramian formation. Phase 1 then labels arms as "current
    behavior" vs "proposed" accordingly.
    """

    torchjd_version: str
    torchjd_path: str
    # (a) API surface
    weighting_call_ref: SourceRef
    gramian_weighting_call_ref: SourceRef
    engine_compute_gramian_ref: SourceRef
    gramian_computer_ref: SourceRef
    gramian_accumulator_ref: SourceRef
    compute_gramian_impl_ref: SourceRef
    # (b) UPGrad QP
    upgrad_weighting_ref: SourceRef
    quadprog_projector_ref: SourceRef
    to_array_ref: SourceRef
    solve_qp_ref: SourceRef
    solve_already_fp64_cpu: bool
    solve_dtype: str  # "numpy.float64"
    solve_device: str  # "cpu"
    # (c) AlignedMTL eigh
    aligned_mtl_weighting_ref: SourceRef
    aligned_mtl_eigh_ref: SourceRef
    aligned_mtl_dtype: str  # "native (inherits Gramian dtype)"
    aligned_mtl_device: str  # "native (inherits Gramian device)"
    # Validation
    validation_reports: tuple = field(default_factory=tuple)
    validation_max_rel_err: float = 1.0
    validation_passed: bool = False
    # Output location
    findings_path: Path = config.PATHS.phase0_findings


def _torchjd_version() -> str:
    """torchjd 0.17.0 doesn't expose __version__; read it from package metadata."""
    try:
        from importlib.metadata import version

        return version("torchjd")
    except Exception:
        import torchjd

        return getattr(torchjd, "__version__", "unknown")


def _introspect() -> Phase0Findings:
    """Locate symbols in the installed torchjd and capture source references."""
    import torchjd
    from torchjd.aggregation import UPGradWeighting, AlignedMTLWeighting
    from torchjd.aggregation._weighting_bases import _GramianWeighting, Weighting
    from torchjd.autogram import Engine
    from torchjd.autogram._gramian_computer import (
        JacobianBasedGramianComputerWithCrossTerms,
        GramianComputer,
    )
    from torchjd.autogram._gramian_accumulator import GramianAccumulator
    from torchjd._linalg._gramian import compute_gramian
    from torchjd._linalg._dual_cone import (
        QuadprogProjector,
        _to_array,
    )

    # The solve_qp call lives inside QuadprogProjector._project_weight_vector.
    solve_qp_ref = _src_ref(QuadprogProjector._project_weight_vector, "QuadprogProjector._project_weight_vector")
    solve_already_fp64_cpu = True  # confirmed by source: _to_array forces float64 + .cpu()

    return Phase0Findings(
        torchjd_version=_torchjd_version(),
        torchjd_path=getattr(torchjd, "__file__", "?"),
        weighting_call_ref=_src_ref(Weighting.__call__, "Weighting.__call__"),
        gramian_weighting_call_ref=_src_ref(_GramianWeighting.__call__, "_GramianWeighting.__call__"),
        engine_compute_gramian_ref=_src_ref(Engine.compute_gramian, "Engine.compute_gramian"),
        gramian_computer_ref=_src_ref(GramianComputer, "GramianComputer"),
        gramian_accumulator_ref=_src_ref(GramianAccumulator.accumulate_gramian, "GramianAccumulator.accumulate_gramian"),
        compute_gramian_impl_ref=_src_ref(compute_gramian, "compute_gramian"),
        upgrad_weighting_ref=_src_ref(UPGradWeighting.forward, "UPGradWeighting.forward"),
        quadprog_projector_ref=_src_ref(QuadprogProjector.__call__, "QuadprogProjector.__call__"),
        to_array_ref=_src_ref(_to_array, "_to_array"),
        solve_qp_ref=solve_qp_ref,
        solve_already_fp64_cpu=solve_already_fp64_cpu,
        solve_dtype="numpy.float64",
        solve_device="cpu",
        aligned_mtl_weighting_ref=_src_ref(AlignedMTLWeighting.forward, "AlignedMTLWeighting.forward"),
        aligned_mtl_eigh_ref=_src_ref(AlignedMTLWeighting._compute_balance_transformation, "AlignedMTLWeighting._compute_balance_transformation"),
        aligned_mtl_dtype="native (inherits Gramian dtype via torch.linalg.eigh)",
        aligned_mtl_device="native (inherits Gramian device)",
    )


# ---------------------------------------------------------------------------
# Report writing
# ---------------------------------------------------------------------------

_FINDINGS_TEMPLATE = """\
# Phase 0: torchjd introspection and fp64 reimplementation validation

Installed package: **torchjd {version}** at `{path}`.

## (a) Aggregator / Weighting API surface and the autogram engine

The library cleanly separates *aggregation* (produces an aggregated gradient
from a Jacobian matrix) from *weighting* (produces a length-m weight vector from
a Gramian). For the Gramian-based path that this harness studies, only the
weighting matters:

- `{weighting_call}` — `Weighting.__call__(stat)`: the abstract entry point.
- `{gramian_weighting_call}` — `_GramianWeighting.__call__(gramian)`: the
  Gramian-flavored specialization. UPGrad, AlignedMTL, and MGDA all consume the
  Gramian through this interface.

The autogram engine entry point is `{engine_compute_gramian}`
(`Engine.compute_gramian(losses)`). Internally:

- `{gramian_computer}` (`JacobianBasedGramiansComputerWithCrossTerms`) is the
  stateful computer. **Deviation from the brief's mental model, documented
  honestly**: torchjd {version} does *not* form per-layer partial Gramians and
  accumulate them. Instead it **sums the per-parameter Jacobians first**
  (`summed_jacobian += jacobian_matrix`) and calls `compute_gramian` **once** on
  the full summed Jacobian, only at the end.
- `{gramian_accumulator}` (`GramianAccumulator.accumulate_gramian`) then adds
  the resulting Gramian into a running `PSDMatrix` accumulator with `add_`.
- `{compute_gramian_impl}` is the formation kernel: `matrix @ matrix.T` (or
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
`{upgrad_weighting}`:

    U = diag(pref_weights(G))            # default pref = uniform 1/m
    W = projector(U, G)                  # one QP per preference vector
    return sum(W, dim=1)

The projector is `{quadprog_projector}` (`QuadprogProjector`), which at
`{to_array}` converts the Gramian to a numpy array via:

    tensor.cpu().detach().numpy().astype(numpy.float64)

and at `{solve_qp}` calls `solve_qp(G, zeros, -I, -u, solver="quadprog")` —
**numpy float64 on CPU**. The result is cast back to the Gramian's dtype/device
at the end of `QuadprogProjector.__call__`.

**Verdict: solve_already_fp64_cpu = `{solve_already_fp64_cpu}`.** The QP solve
that produces UPGrad's weights already runs in float64 on CPU. The *only*
dtype-exposed steps for UPGrad are therefore (1) Gramian **formation** (in the
Jacobian's dtype) and (2) the `normalize`/`regularize` pre-solve torch ops (also
in the Gramian's dtype).

**Consequence for the harness (relabeling, per the brief's instruction):** the
correctness claim relocates to Gramian formation. Phase 1's arms are labeled:

- **"current behavior"** = fp32 Gramian formed on GPU → fp64 numpy solve on CPU.
  This is what torchjd {version} does today.
- **"proposed"** = fp64 Gramian formed on GPU → fp64 solve on GPU (the
  latency feature) OR fp64 solve on CPU (the current solve, but now fed a
  correct Gramian).

The fp32-vs-fp64 *solve* contrast for UPGrad becomes a **latency** question
(CPU round-trip cost), not a correctness question. The correctness contrast is
**formation dtype** (arm A vs B vs C).

## (c) AlignedMTL's eigendecomposition — dtype-native, the genuinely fragile path

`{aligned_mtl_weighting}` builds the balance transformation `B` via
`{aligned_mtl_eigh}`, which calls `torch.linalg.eigh(M, UPLO="U")` **directly** —
pure torch, no numpy, no CPU round-trip. dtype = `{aligned_mtl_dtype}`; device =
`{aligned_mtl_device}`.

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
{validation_table}

**Overall: max rel err = `{validation_max_rel_err:.3e}`, passed = `{validation_passed}`**
(rtol = {rtol}).

The UPGrad fp64-cpu arm uses qpsolvers exactly as torchjd does, so the match is
expected at machine precision. The torch-native FISTA solver (used for the
fp32-gpu / fp64-gpu arms in Phase 1) is *not* asserted to match quadprog — its
drift in fp32 is precisely what Phase 1 measures.
"""


def _format_findings(findings: Phase0Findings) -> str:
    rows = []
    for r in findings.validation_reports:
        rows.append(
            f"| {r.aggregator} | {r.max_rel_err:.3e} | {r.n_trials} | {r.rtol:.0e} | {'yes' if r.passed else 'no'} |"
        )
    return _FINDINGS_TEMPLATE.format(
        version=findings.torchjd_version,
        path=findings.torchjd_path,
        weighting_call=findings.weighting_call_ref,
        gramian_weighting_call=findings.gramian_weighting_call_ref,
        engine_compute_gramian=findings.engine_compute_gramian_ref,
        gramian_computer=findings.gramian_computer_ref,
        gramian_accumulator=findings.gramian_accumulator_ref,
        compute_gramian_impl=findings.compute_gramian_impl_ref,
        upgrad_weighting=findings.upgrad_weighting_ref,
        quadprog_projector=findings.quadprog_projector_ref,
        to_array=findings.to_array_ref,
        solve_qp=findings.solve_qp_ref,
        solve_already_fp64_cpu=findings.solve_already_fp64_cpu,
        aligned_mtl_weighting=findings.aligned_mtl_weighting_ref,
        aligned_mtl_eigh=findings.aligned_mtl_eigh_ref,
        aligned_mtl_dtype=findings.aligned_mtl_dtype,
        aligned_mtl_device=findings.aligned_mtl_device,
        validation_table="\n".join(rows) or "| (none) | - | - | - | - |",
        validation_max_rel_err=findings.validation_max_rel_err,
        validation_passed=findings.validation_passed,
        rtol=config.REIMPL_VALIDATION_RTOL,
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run(seed: int = config.MASTER_SEED) -> Phase0Findings:
    """Introspect torchjd, validate the fp64 reimpl, and write the findings file.

    CPU-only; safe to run on the Mac author box. Returns the frozen findings.
    """
    findings = _introspect()
    reports = validate_all(rtol=config.REIMPL_VALIDATION_RTOL)
    findings = Phase0Findings(
        **{**findings.__dict__,
           "validation_reports": reports,
           "validation_max_rel_err": max(r.max_rel_err for r in reports),
           "validation_passed": all(r.passed for r in reports),
           }
    )
    config.ensure_results_dir()
    Path(findings.findings_path).write_text(_format_findings(findings))
    return findings


__all__ = ["Phase0Findings", "SourceRef", "run"]
