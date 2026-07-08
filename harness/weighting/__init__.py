"""Dtype/device-parametrized reimplementations of torchjd's weightings.

These mirror the *math* of torchjd's :class:`UPGradWeighting`,
:class:`AlignedMTLWeighting`, and :class:`MGDAWeighting` exactly, but expose the
dtype and device of both the Gramian consumption and the weighting solve as
parameters. This is what lets Phase 1 contrast fp32 vs fp64 solves on GPU vs
CPU.

Validation (in :mod:`harness.weighting.validate`, run by Phase 0) certifies that
the fp64 reimplementation matches torchjd's own output to relative tolerance
1e-10 on random well-conditioned inputs. The fp32 arms are intentionally *not*
required to match torchjd — the whole point is to measure how far they drift.
"""
