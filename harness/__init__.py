"""TorchJD FP64 Gramian benchmark harness.

Investigates whether FP64 Gramian accumulation and FP64 aggregator-weighting
solves are necessary to preserve UPGrad's non-conflict guarantee in the
near-singular, conflicting-gradient regime, and whether the FP64 path is
economical on 1:2 FP64 hardware (Tesla P100, V100).

See the agent brief in the workspace root for the full specification.
"""

__version__ = "0.1.0"
