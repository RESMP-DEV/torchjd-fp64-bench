#!/usr/bin/env bash
# scripts/deploy.sh - rsync the harness tree to the CUDA host and prepare it there.
#
# Mirrors nbd-vram/scripts/deploy.sh: env-driven, no committed hostnames.
#
# Configure the host via env:
#   P100_HOST=gpu P100_USER=kearm scripts/deploy.sh
#
# P100_HOST is the SSH alias or hostname of the CUDA box (the workspace's
# ~/.ssh/config defines `gpu` -> 192.168.1.169 as the canonical alias).
# P100_USER defaults to \$USER; P100_DEST defaults to ~/torchjd-fp64-bench.
set -euo pipefail

HOST="${P100_HOST:?set P100_HOST to the CUDA host SSH alias or IP (e.g. gpu)}"
USER="${P100_USER:-$USER}"
DEST="${P100_DEST:-/home/$USER/torchjd-fp64-bench}"

HERE="$(cd "$(dirname "$0")/.." && pwd)"
echo "[deploy] rsync $HERE -> $USER@$HOST:$DEST"
rsync -az --delete \
    --exclude '.git' --exclude '.venv' --exclude '__pycache__' \
    --exclude '.pytest_cache' --exclude '*.egg-info' \
    --exclude 'results' \
    "$HERE/" "$USER@$HOST:$DEST/"

echo "[deploy] remote: create venv + install deps (cu126 torch pin honors P100 sm_60)"
ssh "$USER@$HOST" "cd '$DEST' && \\
    python3 -m venv .venv && . .venv/bin/activate && \\
    pip install --upgrade pip && \\
    pip install --index-url https://download.pytorch.org/whl/cu126 torch && \\
    pip install 'torchjd[quadprog_projector]' pandas matplotlib mpmath pytest pytest-cov click && \\
    pip install -e ."

echo "[deploy] done. Run phases with: ssh $USER@$HOST 'cd $DEST && . .venv/bin/activate && python -m harness phase1 --quick'"
