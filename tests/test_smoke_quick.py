"""Smoke test: `--quick` exercises every phase end-to-end in minutes.

The brief mandates a ``--quick`` flag that "runs every phase end to end in
minutes; run it first, fix everything it surfaces, then run the full sweeps."
This test invokes each subcommand via subprocess (so it exercises the real
``python -m harness`` entry points, not just the Python APIs) and asserts the
expected output artifacts appear.

Marked slow because it runs the full pipeline; skip on CI with
``-m "not slow"`` if a time budget is tight.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
_RESULTS = _ROOT / "results"


pytestmark = pytest.mark.slow


def _run(*args: str, timeout: int = 300) -> subprocess.CompletedProcess:
    """Run `python -m harness <args>` from the project root."""
    env = {**os.environ, "PYTHONPATH": str(_ROOT)}
    return subprocess.run(
        [sys.executable, "-m", "harness", *args],
        cwd=str(_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def test_phase0_quick_writes_findings():
    proc = _run("phase0")
    assert proc.returncode == 0, proc.stderr
    assert (_RESULTS / "phase0_findings.md").exists()
    text = (_RESULTS / "phase0_findings.md").read_text()
    # The smoking gun: solve_already_fp64_cpu must be documented.
    assert "solve_already_fp64_cpu = `True`" in text or "CONFIRMED fp64 on CPU" in text


def test_phase1_quick_writes_csv_and_figures():
    proc = _run("phase1", "--quick", timeout=600)
    assert proc.returncode == 0, proc.stderr
    csv = _RESULTS / "phase1_gramian_study.csv"
    assert csv.exists() and csv.stat().st_size > 0
    figs = list((_RESULTS / "figures").glob("phase1_*.png"))
    assert len(figs) >= 1, f"no Phase 1 figures produced; stderr: {proc.stderr}"


def test_phase2_quick_writes_csvs():
    proc = _run("phase2", "--quick", timeout=600)
    assert proc.returncode == 0, proc.stderr
    assert (_RESULTS / "phase2_per_step.csv").exists()
    assert (_RESULTS / "phase2_trajectories.csv").exists()


def test_phase3_quick_writes_csvs():
    proc = _run("phase3", "--quick", timeout=600)
    assert proc.returncode == 0, proc.stderr
    assert (_RESULTS / "phase3_latency.csv").exists()
    assert (_RESULTS / "phase3_envelope.csv").exists()


def test_report_assembles():
    proc = _run("report")
    assert proc.returncode == 0, proc.stderr
    report = _RESULTS / "report.md"
    assert report.exists()
    text = report.read_text()
    # The report must issue an explicit verdict on each hypothesis.
    assert "H1 (correctness)" in text
    assert "H2 (economics)" in text
    # And the kill criteria.
    assert "**K1**" in text
    assert "**K2**" in text
    assert "**K3**" in text
