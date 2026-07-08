"""Command-line interface: one click group with subcommands phase0..phase3, report.

Honors the brief's suggested invocations::

    python -m harness phase0
    python -m harness phase1 --quick, then python -m harness phase1
    python -m harness phase2 --dataset fashionmnist --batch 256
    python -m harness phase3 --sidecar cuda:1 --price "P100=30" --price "RTX3090=700"
    python -m harness report

Every subcommand accepts ``--quick`` (minutes end-to-end). ``--full`` unlocks the
complete grid. Phase 3 accepts repeated ``--price "NAME=USD"`` and
``--assume-power-limit "NAME=W"`` annotations.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import click
import numpy as np
import torch

from harness import config


# ---------------------------------------------------------------------------
# Shared option processing
# ---------------------------------------------------------------------------

def _seed_everything(seed: int) -> None:
    """Seed torch, numpy, and python's RNG for reproducibility. Logged upstream."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _parse_kv_assignments(values: tuple[str, ...], parse: type) -> dict[str, float]:
    """Parse repeated ``NAME=VALUE`` strings into a dict. Used for --price and
    --assume-power-limit."""
    out: dict[str, float] = {}
    for v in values:
        if "=" not in v:
            raise click.BadParameter(f"expected NAME=VALUE, got {v!r}")
        name, _, raw = v.partition("=")
        try:
            out[name.strip()] = parse(raw.strip())
        except ValueError:
            raise click.BadParameter(f"VALUE in {v!r} is not a valid {parse.__name__}") from None
    return out


# ---------------------------------------------------------------------------
# Group + global options
# ---------------------------------------------------------------------------

@click.group()
@click.option(
    "--seed",
    type=int,
    default=config.MASTER_SEED,
    show_default=True,
    help="Master RNG seed (torch, numpy, python). Logged at the top of the report.",
)
@click.pass_context
def cli(ctx: click.Context, seed: int) -> None:
    """TorchJD FP64 Gramian benchmark harness.

    Investigates whether FP64 Gramian accumulation and FP64 aggregator-weighting
    solves preserve UPGrad's non-conflict guarantee, and whether the FP64 path
    is economical on 1:2 FP64 hardware.
    """
    ctx.ensure_object(dict)
    ctx.obj["seed"] = seed
    _seed_everything(seed)
    config.ensure_results_dir()
    # Record the seed + git/env provenance for the report.
    provenance = {
        "master_seed": seed,
        "torch_version": torch.__version__,
        "torchjd_version": _torchjd_version(),
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }
    Path(config.PATHS.results_dir / "run_provenance.json").write_text(json.dumps(provenance, indent=2))


def _torchjd_version() -> str:
    try:
        from importlib.metadata import version

        return version("torchjd")
    except Exception:
        try:
            import torchjd

            return getattr(torchjd, "__version__", "unknown")
        except Exception:
            return "not-installed"


# Common --quick / --full flags, applied to the experiment phases.
_quick_option = click.option("--quick", is_flag=True, help="Run a minutes-scale end-to-end sweep.")
_full_option = click.option("--full", is_flag=True, help="Unlock the complete grid (m in {4,512}, n=1e7).")


# ---------------------------------------------------------------------------
# phase0: introspection (blocking)
# ---------------------------------------------------------------------------

@cli.command("phase0")
@click.pass_context
def phase0_cmd(ctx: click.Context) -> None:
    """Introspect the installed torchjd source and validate the fp64 reimplementation.

    Blocking: must complete before any experiment code is frozen. Confirms or
    refutes that UPGrad's solve already runs in numpy float64 on CPU via
    qpsolvers, which relocates the correctness claim to Gramian formation if so.
    Writes results/phase0_findings.md (the first section of the final report).
    """
    from harness import phase0

    click.echo("[phase0] introspecting installed torchjd and validating fp64 reimplementation...")
    findings = phase0.run(seed=ctx.obj["seed"])
    click.echo(f"[phase0] wrote {findings.findings_path}")
    click.echo(f"[phase0] solve-already-fp64-cpu: {findings.solve_already_fp64_cpu}")
    click.echo(f"[phase0] validation max rel error: {findings.validation_max_rel_err:.3e}")


# ---------------------------------------------------------------------------
# phase1: synthetic Gramian study (the core result)
# ---------------------------------------------------------------------------

@cli.command("phase1")
@_quick_option
@_full_option
@click.option("--fp16-arm", is_flag=True, help="Add the FP16 + loss-scale arm (Volta underflow trap).")
@click.option(
    "--aggregators",
    default="upgrad",
    show_default=True,
    help="Comma-separated subset: upgrad,alignedmtl,mgda.",
)
@click.pass_context
def phase1_cmd(ctx: click.Context, quick: bool, full: bool, fp16_arm: bool, aggregators: str) -> None:
    """Synthetic Gramian factorial study. The core correctness result.

    Formation arms (A), (A'), (B), (C), optional (D) crossed with solve dtypes,
    binned by *measured* condition number of the fp64 reference Gramian.
    """
    from harness import phase1

    aggs = tuple(a.strip().lower() for a in aggregators.split(",") if a.strip())
    grids = config.grids_for(quick=quick, full=full)
    click.echo(f"[phase1] mode={'quick' if quick else 'full' if full else 'default'} grids={grids}")
    out = phase1.run(grids=grids, aggregators=aggs, fp16_arm=fp16_arm, seed=ctx.obj["seed"])
    click.echo(f"[phase1] wrote {out.csv} and {len(out.figures)} figure(s)")


# ---------------------------------------------------------------------------
# phase2: real IWRM run
# ---------------------------------------------------------------------------

@cli.command("phase2")
@_quick_option
@click.option(
    "--dataset",
    type=click.Choice(["fashionmnist", "cifar10"]),
    default="fashionmnist",
    show_default=True,
)
@click.option("--batch", type=int, default=256, show_default=True)
@click.option("--epochs", type=int, default=None, help="Override epoch count (quick picks a small default).")
@click.option("--seeds", type=int, default=3, show_default=True, help="Seeds per training arm.")
@click.pass_context
def phase2_cmd(
    ctx: click.Context,
    quick: bool,
    dataset: str,
    batch: int,
    epochs: int | None,
    seeds: int,
) -> None:
    """Real instance-wise risk minimization run on FashionMNIST or CIFAR-10."""
    from harness import phase2

    out = phase2.run(
        dataset=dataset,
        batch=batch,
        epochs=epochs,
        seeds=seeds,
        quick=quick,
        seed=ctx.obj["seed"],
    )
    click.echo(f"[phase2] wrote {out.step_csv} and {out.traj_csv}")


# ---------------------------------------------------------------------------
# phase3: placement and wall clock
# ---------------------------------------------------------------------------

@cli.command("phase3")
@_quick_option
@click.option("--sidecar", default=None, help='Sidecar device, e.g. "cuda:1". Skipped on single-GPU hosts.')
@click.option(
    "--price",
    "prices",
    multiple=True,
    help='Repeatable price annotation: --price "P100=30" --price "RTX3090=700".',
)
@click.option(
    "--assume-power-limit",
    "power_limits",
    multiple=True,
    help='Repeatable declared TDP annotation: --assume-power-limit "P100=250". Never sets limits.',
)
@click.pass_context
def phase3_cmd(
    ctx: click.Context,
    quick: bool,
    sidecar: str | None,
    prices: tuple[str, ...],
    power_limits: tuple[str, ...],
) -> None:
    """Placement and wall-clock study. Produces the (n,B) envelope + price-perf table."""
    from harness import phase3

    price_map = {**config.DEFAULT_PRICES, **_parse_kv_assignments(prices, float)}
    power_map = _parse_kv_assignments(power_limits, float)
    out = phase3.run(
        sidecar=sidecar,
        prices=price_map,
        power_limits=power_map,
        quick=quick,
        seed=ctx.obj["seed"],
    )
    click.echo(f"[phase3] wrote {out.latency_csv}, {out.envelope_csv}, {out.priceperf_csv}")


# ---------------------------------------------------------------------------
# report: assemble everything
# ---------------------------------------------------------------------------

@cli.command("report")
@click.pass_context
def report_cmd(ctx: click.Context) -> None:
    """Assemble results/report.md from CSVs and figures, with K1/K2/K3 verdicts."""
    from harness import report

    path = report.assemble(seed=ctx.obj["seed"])
    click.echo(f"[report] wrote {path}")


def main() -> None:
    """Console-script entry point."""
    cli(standalone_mode=True)


if __name__ == "__main__":
    main()
