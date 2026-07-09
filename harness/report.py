"""Assemble the final report from CSVs, figures, and the Phase 0 findings.

The report ends with one verdict paragraph per hypothesis (H1 correctness, H2
economics), each citing the specific figures and CSVs that support it, plus the
K1/K2/K3 kill-criteria verdicts and exact reproduction commands. Negative
results are reported prominently, not buried.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from harness import config


def _verdict_k1(phase1_df: pd.DataFrame | None) -> tuple[str, bool, str]:
    """K1: arm (B) within 2x of arm (C) on violation rate & weight error across
    the certified sweep => FP64 hardware unnecessary, recommend against the feature.

    Subtlety: arm C IS the ground truth (fp64 formation + fp64 solve), so its
    relative_weight_error is exactly 0 by construction. Taking a ratio B/C on
    weight error is therefore degenerate (division by zero). The correct
    interpretation of "B within 2x of C": arm B's weights should be numerically
    indistinguishable from arm C's. Since w_star = w_C, arm B's
    relative_weight_error column IS the direct B-vs-C divergence ||w_B - w_C||
    / ||w_C||. We check it against an absolute threshold (1e-6 relative) rather
    than a ratio. For violation rate, both arms can have a nonzero structural
    floor (from reg_eps regularization), so the ratio B/C is meaningful there;
    when both are ~0 they match trivially.
    """
    if phase1_df is None or phase1_df.empty:
        return "inconclusive", False, "Phase 1 CSV not available."
    sub = phase1_df[
        (phase1_df["aggregator"] == "upgrad")
        & (phase1_df["formation_arm"].isin(["B", "C"]))
    ]
    if sub.empty:
        return "inconclusive", False, "No B/C arm rows."
    b = sub[sub["formation_arm"] == "B"]
    c = sub[sub["formation_arm"] == "C"]

    # Violation-rate axis: ratio B/C is meaningful when both have a structural
    # floor. When both ~0, they match (ratio -> 1).
    b_viol = float(b["violation_rate_tau0"].mean())
    c_viol = float(c["violation_rate_tau0"].mean())
    viol_within = b_viol <= config.K1_FACTOR * max(c_viol, 1e-12) or b_viol < 1e-9

    # Weight-error axis: arm C is the ground truth (error = 0), so check arm B's
    # absolute divergence from C directly. K1 fires if B's weights match C's to
    # better than 1e-6 relative — the level at which FP64 hardware made no
    # difference to the weights.
    b_werr = float(b["relative_weight_error"].mean())
    werr_within = b_werr < config.K1_WEIGHT_ERROR_ABS_THRESHOLD

    killed = bool(viol_within and werr_within)
    msg = (
        f"B vs C: violation rate B={b_viol:.4f} C={c_viol:.4f} "
        f"({'within' if viol_within else 'outside'} {config.K1_FACTOR}x); "
        f"B weight error vs ground truth = {b_werr:.3e} "
        f"({'below' if werr_within else 'above'} abs threshold "
        f"{config.K1_WEIGHT_ERROR_ABS_THRESHOLD:.0e})."
    )
    return ("KILLED" if killed else "not triggered", killed, msg)


def _verdict_k2(phase1_df: pd.DataFrame | None, phase2_df: pd.DataFrame | None) -> tuple[str, str]:
    """K2: if fp32 violations only appear at measured kappa >= 1e12, downgrade."""
    if phase1_df is None or phase1_df.empty:
        return "inconclusive", "Phase 1 CSV not available."
    a = phase1_df[(phase1_df["aggregator"] == "upgrad") & (phase1_df["formation_arm"] == "A")]
    if a.empty:
        return "inconclusive", "No arm A rows."
    viol_by_kappa = a.groupby("measured_kappa")["violation_rate_tau0"].mean()
    min_kappa_with_viol = viol_by_kappa[viol_by_kappa > 0].index.min() if (viol_by_kappa > 0).any() else None
    # Phase 2 visited kappa range.
    p2_max_cond = phase2_df["cond_fp64"].max() if (phase2_df is not None and "cond_fp64" in phase2_df.columns) else float("nan")
    if min_kappa_with_viol is None:
        return "no fp32 violations observed", "Arm A showed no violations across the sweep."
    downgrade = bool(min_kappa_with_viol >= config.K2_KAPPA_THRESHOLD)
    msg = (
        f"fp32 violations first appear at measured kappa ~{min_kappa_with_viol:.1e} "
        f"(K2 threshold {config.K2_KAPPA_THRESHOLD:.0e}). "
        f"Phase 2 visited cond(G) up to {p2_max_cond:.1e}."
    )
    if downgrade:
        msg += " Downgrade: real training may never reach the failure regime."
    return ("downgraded" if downgrade else "not downgraded", msg)


def _verdict_k3(phase2_df: pd.DataFrame | None) -> tuple[str, str]:
    """K3: if Phase 2 trajectories are indistinguishable, reframe as robustness/determinism."""
    if phase2_df is None or phase2_df.empty:
        return "inconclusive", "Phase 2 trajectory data not available."
    if "loss_mean" not in phase2_df.columns or "arm" not in phase2_df.columns:
        return "inconclusive", "Phase 2 missing loss/arm columns."
    fp32 = phase2_df[phase2_df["arm"] == "fp32"].groupby("step")["loss_mean"].mean()
    fp64 = phase2_df[phase2_df["arm"] == "fp64"].groupby("step")["loss_mean"].mean()
    common = fp32.index.intersection(fp64.index)
    if len(common) < 2:
        return "inconclusive", "Insufficient overlapping steps."
    diff = (fp32.loc[common] - fp64.loc[common]).abs()
    rel = diff / fp64.loc[common].abs().clip(lower=1e-6)
    indistinguishable = bool(rel.mean() < 0.02)  # <2% mean relative difference
    msg = f"mean relative loss difference between arms: {rel.mean():.4f}"
    if indistinguishable:
        msg += ". Trajectories indistinguishable -> reframe as robustness/determinism, not correctness."
    return ("reframed" if indistinguishable else "distinguishable", msg)


def _df_to_md(df: pd.DataFrame) -> str:
    """Render a DataFrame as a markdown table without requiring tabulate."""
    if df is None or df.empty:
        return "_(empty)_"
    # Reset index if it's meaningful (e.g., a pivot).
    if df.index.name is not None or not isinstance(df.index, pd.RangeIndex):
        df = df.reset_index()
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = []
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                cells.append(f"{v:.4e}" if (v != 0 and abs(v) < 1e-2) else f"{v:.4g}")
            else:
                cells.append(str(v))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *rows])


def _read_csv_safe(path: Path) -> pd.DataFrame | None:
    """Read a CSV, returning None if the file is missing or empty (no columns)."""
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return None
    if df.columns.empty or len(df) == 0:
        return None
    return df


def assemble(seed: int = config.MASTER_SEED) -> Path:
    """Assemble results/report.md from the phase CSVs + figures."""
    config.ensure_results_dir()

    # Load whatever CSVs exist (phases may have been skipped or produced empty files).
    p0 = config.PATHS.phase0_findings.read_text() if config.PATHS.phase0_findings.exists() else "_(Phase 0 not run)_"
    p1_df = _read_csv_safe(config.PATHS.phase1_csv)
    p2_step_df = _read_csv_safe(config.PATHS.phase2_step_csv)
    p2_traj_df = _read_csv_safe(config.PATHS.phase2_traj_csv)
    p3_latency_df = _read_csv_safe(config.PATHS.phase3_latency_csv)
    p3_envelope_df = _read_csv_safe(config.PATHS.phase3_envelope_csv)
    p3_pp_df = _read_csv_safe(config.PATHS.phase3_priceperf_csv)
    prov_path = config.PATHS.results_dir / "run_provenance.json"
    prov = json.loads(prov_path.read_text()) if prov_path.exists() else {}

    # Verdicts.
    k1_state, k1_killed, k1_msg = _verdict_k1(p1_df)
    k2_state, k2_msg = _verdict_k2(p1_df, p2_step_df)
    k3_state, k3_msg = _verdict_k3(p2_traj_df)

    # H1 / H2 verdict paragraphs.
    h1_supported = not (k1_killed)

    # Determine whether this report was assembled from quick-scale data only.
    # If Phase 1 only has small-n rows, the verdicts are provisional.
    is_quick = False
    if p1_df is not None and "n" in p1_df.columns:
        is_quick = bool((p1_df["n"] <= int(1e5)).all())
    banner = (
        "\n> ⚠️ **PROVISIONAL — quick/small-scale data only.** This report was "
        "assembled from a quick or CPU-only run. The K1/K2/K3 verdicts below are "
        "**not final**: the full host sweep at n ∈ {1e6, 1e7} across the certified "
        "kappa grid is required before any hypothesis is accepted or rejected. "
        "Re-run `phase1` (without `--quick`) on the CUDA host, then `report`.\n"
        if is_quick else ""
    )

    h1_para = (
        "**H1 (correctness):** " +
        (f"SUPPORTED. " if h1_supported else "FALSIFIED (K1 triggered). ") +
        f"K1={k1_state} ({k1_msg}); K2={k2_state} ({k2_msg}); K3={k3_state} ({k3_msg}). " +
        f"Supporting evidence: {config.PATHS.phase1_csv.name}, "
        f"figures/phase1_*.png."
    )
    h2_para = (
        "**H2 (economics):** " +
        (f"see the (n,B) envelope in {config.PATHS.phase3_envelope_csv.name} and the "
         f"price-performance table in {config.PATHS.phase3_priceperf_csv.name}. ") +
        (f"Measured fp64 GFLOPS/$ across devices is in the priceperf CSV." if p3_pp_df is not None else "Phase 3 not run.")
    )

    # Figures list.
    figs = sorted(config.PATHS.figs_dir.glob("*.png")) if config.PATHS.figs_dir.exists() else []

    md = []
    md.append(f"# TorchJD FP64 Gramian benchmark — report\n")
    md.append(f"_Master seed: {seed}. Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}._\n")
    md.append(f"_Provenance: torch={prov.get('torch_version','?')}, "
              f"torchjd={prov.get('torchjd_version','?')}, "
              f"cuda_available={prov.get('cuda_available','?')}, "
              f"device_count={prov.get('device_count','?')}._\n")
    md.append("\n---\n")
    md.append("## Phase 0 — introspection\n")
    md.append(p0)
    md.append("\n---\n")
    md.append("## Phase 1 — synthetic Gramian study\n")
    if p1_df is not None:
        md.append(f"_{len(p1_df)} rows in {config.PATHS.phase1_csv.name}._\n")
        # Pivot summary.
        sub = p1_df[(p1_df["aggregator"] == "upgrad") & (p1_df["solve"] == "fp64-cpu")]
        if not sub.empty:
            kappa_bins = pd.cut(sub["measured_kappa"], bins=[0, 1e4, 1e8, 1e16])
            piv = sub.pivot_table(index="formation_arm", columns=kappa_bins,
                                  values="relative_weight_error", aggfunc="mean")
            md.append("\nRelative weight error by arm x kappa bin:\n")
            md.append(_df_to_md(piv) + "\n")
    else:
        md.append("_Phase 1 not run._\n")
    md.append("\n---\n")
    md.append("## Phase 2 — real IWRM run\n")
    if p2_step_df is not None:
        md.append(f"_{len(p2_step_df)} per-step rows, {len(p2_traj_df) if p2_traj_df is not None else 0} trajectory rows._\n")
        if "weight_divergence" in p2_step_df.columns:
            md.append(f"\nMean per-step weight divergence (fp32 vs fp64): "
                      f"{p2_step_df['weight_divergence'].mean():.4e}\n")
    else:
        md.append("_Phase 2 not run._\n")
    md.append("\n---\n")
    md.append("## Phase 3 — placement and wall clock\n")
    if p3_envelope_df is not None:
        md.append(f"\n{(len(p3_envelope_df))} envelope rows in {config.PATHS.phase3_envelope_csv.name}._\n")
        within = p3_envelope_df[p3_envelope_df.get("within_envelope", False) == True] if "within_envelope" in p3_envelope_df.columns else pd.DataFrame()
        md.append(f"\nCells within the <10% overhead envelope: {len(within)}/{len(p3_envelope_df)}.\n")
    if p3_pp_df is not None and not p3_pp_df.empty:
        md.append("\n### Price-performance table\n")
        md.append(_df_to_md(p3_pp_df) + "\n")
    else:
        md.append("_Phase 3 not run (or CPU-only host — no devices to benchmark)._\n")
    md.append("\n---\n")
    if banner:
        md.append(banner)
    md.append("## Kill criteria and verdicts\n")
    md.append(f"- **K1** ({k1_state}): {k1_msg}")
    md.append(f"- **K2** ({k2_state}): {k2_msg}")
    md.append(f"- **K3** ({k3_state}): {k3_msg}")
    md.append("\n## Hypothesis verdicts\n")
    md.append(h1_para)
    md.append("")
    md.append(h2_para)
    md.append("\n## Figures\n")
    for f in figs:
        rel = f.relative_to(config.PATHS.results_dir)
        md.append(f"- `{rel}`")
    md.append("\n## Reproduction\n")
    md.append("```bash")
    md.append("python -m harness phase0")
    md.append("python -m harness phase1 --quick   # then without --quick")
    md.append("python -m harness phase2 --dataset fashionmnist --batch 256")
    md.append("python -m harness phase3 --sidecar cuda:1 --price \"P100=30\" --price \"RTX3090=700\"")
    md.append("python -m harness report")
    md.append("```\n")

    out = config.PATHS.report
    out.write_text("\n".join(md))
    return out


__all__ = ["assemble"]
