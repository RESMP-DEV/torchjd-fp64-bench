"""Matplotlib plots for Phase 1 (and reused by Phase 2/3).

The brief specifies three Phase 1 figures:
  - violation rate vs measured kappa, one curve per formation arm at fixed solve,
    and one per solve at fixed formation arm.
  - relative weight error vs kappa, same slicings.
  - heatmap of violation rate over m x kappa.

The expected money plot (if H1 holds): the fp32 curve lifts off the floor
around kappa 1e6..1e8 while fp64 stays flat through 1e12, with arm (B) visibly
tracking one side or the other.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")  # non-interactive backend; safe on headless hosts
import matplotlib.pyplot as plt
import pandas as pd

from harness import config

#: Shared style. Clean, publication-ish, colorblind-friendly.
_STYLE = {
    "figure.dpi": 110,
    "savefig.dpi": 140,
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "lines.linewidth": 2,
    "lines.markersize": 5,
}
plt.rcParams.update(_STYLE)

#: Formation-arm colors / markers, stable across plots.
_ARM_STYLE = {
    "A": {"color": "#d62728", "marker": "o", "label": "A: fp32 GEMM + fp32 accum"},
    "A_prime": {"color": "#ff7f0e", "marker": "s", "label": "A': fp32 GEMM + Kahan fp32"},
    "B": {"color": "#2ca02c", "marker": "^", "label": "B: fp32 GEMM + fp64 accum"},
    "C": {"color": "#1f77b4", "marker": "D", "label": "C: fp64 GEMM + fp64 accum"},
    "D": {"color": "#9467bd", "marker": "P", "label": "D: cuBLAS FP64-on-TC"},
}
_SOLVE_STYLE = {
    "fp32-gpu": {"color": "#d62728", "marker": "o", "label": "solve fp32 GPU"},
    "fp64-gpu": {"color": "#2ca02c", "marker": "^", "label": "solve fp64 GPU"},
    "fp64-cpu": {"color": "#1f77b4", "marker": "D", "label": "solve fp64 CPU (current)"},
}


def _savefig(fig, name: str) -> Path:
    config.ensure_results_dir()
    path = config.PATHS.figs_dir / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Phase 1
# ---------------------------------------------------------------------------

def plot_phase1(rows: Sequence[dict], ci_rows: Sequence[dict]) -> tuple[Path, ...]:
    """Produce the three Phase 1 figures. Returns their paths."""
    df = pd.DataFrame(list(rows))
    if df.empty:
        return ()
    figures = []
    figures.append(_plot_violation_vs_kappa_by_arm(df, aggregator="upgrad", solve="fp64-cpu"))
    figures.append(_plot_violation_vs_kappa_by_solve(df, aggregator="upgrad", arm="C"))
    figures.append(_plot_weight_error_vs_kappa_by_arm(df, aggregator="upgrad", solve="fp64-cpu"))
    figures.append(_plot_violation_heatmap(df, aggregator="upgrad", arm="C", solve="fp64-cpu"))
    return tuple(f for f in figures if f is not None)


def _kappa_bin_sort_key(kbin: str) -> float:
    """Sort '1e6' -> 6, 'nan' -> -inf."""
    if kbin == "nan":
        return float("-inf")
    try:
        return float(kbin.split("e")[1])
    except (IndexError, ValueError):
        return float("-inf")


def _plot_violation_vs_kappa_by_arm(df: pd.DataFrame, *, aggregator: str, solve: str) -> Path | None:
    """Violation rate vs measured kappa, one curve per formation arm."""
    sub = df[(df["aggregator"] == aggregator) & (df["solve"] == solve)]
    if sub.empty:
        return None
    fig, ax = plt.subplots(figsize=(7, 5))
    df2 = sub.assign(kbin=sub["measured_kappa"].apply(_kappa_bin_of))
    grouped = df2.groupby(["kbin", "formation_arm"])["violation_rate_tau0"].mean().unstack()
    kbins = sorted(grouped.index, key=_kappa_bin_sort_key)
    xs = [_kappa_bin_to_float(k) for k in kbins]
    for arm in grouped.columns:
        style = _ARM_STYLE.get(arm, {"color": None, "marker": None, "label": arm})
        ys = [grouped.loc[k, arm] if k in grouped.index else float("nan") for k in kbins]
        ax.plot(xs, ys, marker=style["marker"], color=style["color"], label=style["label"])
    ax.set_xscale("log")
    ax.set_xlabel("measured condition number of $G_\\star$")
    ax.set_ylabel("cone-violation rate ($\\tau=0$)")
    ax.set_title(f"UPGrad violation rate vs kappa — solve={solve}")
    ax.set_ylim(-0.02, 1.02)
    ax.axvspan(1e12, 1e15, alpha=0.08, color="gray", label="beyond-reference-validity")
    ax.legend(fontsize=8, loc="upper left")
    return _savefig(fig, f"phase1_violation_by_arm_solve-{solve}.png")


def _plot_violation_vs_kappa_by_solve(df: pd.DataFrame, *, aggregator: str, arm: str) -> Path | None:
    """Violation rate vs measured kappa, one curve per solve backend (fixed arm)."""
    sub = df[(df["aggregator"] == aggregator) & (df["formation_arm"] == arm)]
    if sub.empty:
        return None
    fig, ax = plt.subplots(figsize=(7, 5))
    df2 = sub.assign(kbin=sub["measured_kappa"].apply(_kappa_bin_of))
    grouped = df2.groupby(["kbin", "solve"])["violation_rate_tau0"].mean().unstack()
    kbins = sorted(grouped.index, key=_kappa_bin_sort_key)
    xs = [_kappa_bin_to_float(k) for k in kbins]
    for solve in grouped.columns:
        style = _SOLVE_STYLE.get(solve, {"color": None, "marker": None, "label": solve})
        ys = [grouped.loc[k, solve] if k in grouped.index else float("nan") for k in kbins]
        ax.plot(xs, ys, marker=style["marker"], color=style["color"], label=style["label"])
    ax.set_xscale("log")
    ax.set_xlabel("measured condition number of $G_\\star$")
    ax.set_ylabel("cone-violation rate ($\\tau=0$)")
    ax.set_title(f"UPGrad violation rate vs kappa — formation arm {arm}")
    ax.set_ylim(-0.02, 1.02)
    ax.axvspan(1e12, 1e15, alpha=0.08, color="gray")
    ax.legend(fontsize=8, loc="upper left")
    return _savefig(fig, f"phase1_violation_by_solve_arm-{arm}.png")


def _plot_weight_error_vs_kappa_by_arm(df: pd.DataFrame, *, aggregator: str, solve: str) -> Path | None:
    """Relative weight error vs kappa, one curve per formation arm."""
    sub = df[(df["aggregator"] == aggregator) & (df["solve"] == solve)]
    if sub.empty:
        return None
    fig, ax = plt.subplots(figsize=(7, 5))
    df2 = sub.assign(kbin=sub["measured_kappa"].apply(_kappa_bin_of))
    grouped = df2.groupby(["kbin", "formation_arm"])["relative_weight_error"].mean().unstack()
    kbins = sorted(grouped.index, key=_kappa_bin_sort_key)
    xs = [_kappa_bin_to_float(k) for k in kbins]
    for arm in grouped.columns:
        style = _ARM_STYLE.get(arm, {"color": None, "marker": None, "label": arm})
        ys = [grouped.loc[k, arm] if k in grouped.index else float("nan") for k in kbins]
        ax.plot(xs, ys, marker=style["marker"], color=style["color"], label=style["label"])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("measured condition number of $G_\\star$")
    ax.set_ylabel("relative weight error vs ground truth")
    ax.set_title(f"UPGrad weight error vs kappa — solve={solve}")
    ax.axvspan(1e12, 1e15, alpha=0.08, color="gray")
    ax.legend(fontsize=8, loc="upper left")
    return _savefig(fig, f"phase1_weighterr_by_arm_solve-{solve}.png")


def _plot_violation_heatmap(df: pd.DataFrame, *, aggregator: str, arm: str, solve: str) -> Path | None:
    """Heatmap of violation rate over m x kappa."""
    sub = df[(df["aggregator"] == aggregator) & (df["formation_arm"] == arm) & (df["solve"] == solve)]
    if sub.empty:
        return None
    fig, ax = plt.subplots(figsize=(7, 5))
    df2 = sub.assign(kbin=df["measured_kappa"].apply(_kappa_bin_of))
    pivot = df2.groupby(["m", "kbin"])["violation_rate_tau0"].mean().unstack()
    pivot = pivot.reindex(columns=sorted(pivot.columns, key=_kappa_bin_sort_key))
    im = ax.imshow(pivot.values, aspect="auto", cmap="Reds_r", vmin=0, vmax=1)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=45)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_xlabel("measured kappa bin")
    ax.set_ylabel("m (number of objectives)")
    ax.set_title(f"UPGrad violation heatmap — arm {arm}, solve {solve}")
    fig.colorbar(im, ax=ax, label="violation rate")
    return _savefig(fig, f"phase1_violation_heatmap_arm-{arm}_solve-{solve}.png")


def _kappa_bin_of(kappa: float) -> str:
    import math

    if kappa != kappa:
        return "nan"
    if kappa < 1:
        return "<1e0"
    e = int(round(math.log10(kappa)))
    return f"1e{e}"


def _kappa_bin_to_float(kbin: str) -> float:
    try:
        return float(kbin)
    except ValueError:
        return 1.0


__all__ = ["plot_phase1"]
