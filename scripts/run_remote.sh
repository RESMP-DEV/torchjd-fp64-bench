#!/usr/bin/env bash
# scripts/run_remote.sh - run one or more harness phases on the CUDA host over SSH.
#
# Usage:
#   P100_HOST=gpu scripts/run_remote.sh phase0 phase1 --quick
#
# Delegates to deploy.sh's env vars (P100_HOST, P100_USER, P100_DEST). Any args
# after the phase subcommands are forwarded to the harness CLI as --flags.
set -euo pipefail

HOST="${P100_HOST:?set P100_HOST to the CUDA host SSH alias or IP (e.g. gpu)}"
USER="${P100_USER:-$USER}"
DEST="${P100_DEST:-/home/$USER/torchjd-fp64-bench}"

# First arg(s) up to the first --flag are the phase name (single subcommand).
PHASE="${1:?usage: run_remote.sh <phase> [--flags...]}"
shift

echo "[run_remote] ssh $USER@$HOST: python -m harness $PHASE $*"
ssh "$USER@$HOST" "cd '$DEST' && . .venv/bin/activate && python -m harness $PHASE $*"
