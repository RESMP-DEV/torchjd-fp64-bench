#!/usr/bin/env bash
set -euo pipefail

AGENT="${AGENT:-torchjd-fp64-bench}"
POLL_SECONDS="${POLL_SECONDS:-60}"
RESULTS_DIR="${RESULTS_DIR:-results}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
LOG="${LOG:-$RESULTS_DIR/guarded_benchmark_$RUN_ID.log}"
STATE="${STATE:-$RESULTS_DIR/guarded_benchmark_$RUN_ID.state.jsonl}"
PY=(env -u LD_LIBRARY_PATH .venv/bin/python)

mkdir -p "$RESULTS_DIR"
exec > >(tee -a "$LOG") 2>&1

state() {
  local status="$1"
  local detail="${2:-}"
  printf '{"ts":"%s","status":"%s","detail":"%s"}\n' \
    "$(date -Is)" "$status" "$detail" >> "$STATE"
}

gpu_free() {
  local gpu_rows compute_rows
  gpu_rows=$(nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)
  compute_rows=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits 2>/dev/null || true)
  if awk -F, -v visible="${CUDA_VISIBLE_DEVICES:-}" '
    BEGIN {
      if (visible == "") {
        all = 1
      } else {
        split(visible, parts, ",")
        for (i in parts) {
          gsub(/ /, "", parts[i])
          want_idx[parts[i]] = 1
        }
      }
    }
    NR == FNR {
      idx = $1
      uuid = $2
      gsub(/ /, "", idx)
      gsub(/ /, "", uuid)
      if (all || want_idx[idx] || want_idx[uuid]) {
        target_uuid[uuid] = 1
      }
      next
    }
    {
      uuid = $1
      gsub(/ /, "", uuid)
      if (target_uuid[uuid]) busy = 1
    }
    END { exit busy ? 0 : 1 }
  ' <(printf '%s\n' "$gpu_rows") <(printf '%s\n' "$compute_rows"); then
    return 1
  fi
  awk -F, -v visible="${CUDA_VISIBLE_DEVICES:-}" '
    BEGIN {
      if (visible == "") {
        all = 1
      } else {
        split(visible, parts, ",")
        for (i in parts) {
          gsub(/ /, "", parts[i])
          want[parts[i]] = 1
        }
      }
    }
    {
      idx = $1
      uuid = $2
      mem = $3
      util = $4
      gsub(/ /, "", idx)
      gsub(/ /, "", uuid)
      gsub(/ /, "", mem)
      gsub(/ /, "", util)
      if ((all || want[idx] || want[uuid]) && (mem > 500 || util > 5)) {
        bad = 1
      }
    }
    END { exit bad ? 1 : 0 }
  ' <<<"$gpu_rows"
}

echo "[guard] log=$LOG"
echo "[guard] state=$STATE"
echo "[guard] supported-present GPUs from nvidia-smi:"
nvidia-smi --query-gpu=index,name,compute_cap,memory.total --format=csv,noheader,nounits
state "waiting" "initial"

while ! gpu_free; do
  echo "[guard] $(date -Is) GPUs not free yet:"
  nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits
  nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader,nounits 2>/dev/null || true
  state "waiting" "gpu_busy"
  sleep "$POLL_SECONDS"
done

echo "[guard] $(date -Is) GPUs appear free; acquiring overnight-compute lock"
state "locking" "gpu_free"
overnight-compute wait --agent "$AGENT"
trap 'overnight-compute release --agent "$AGENT" --status failed >/dev/null 2>&1 || true' EXIT

if ! gpu_free; then
  echo "[guard] GPUs became busy after lock acquisition; releasing without benchmarking"
  overnight-compute release --agent "$AGENT" --status busy
  state "exited" "busy_after_lock"
  trap - EXIT
  exit 3
fi

echo "[guard] locked and free; final nvidia-smi before benchmark"
nvidia-smi
state "running" "benchmark_started"

echo "[guard] torch/cuda check"
"${PY[@]}" - <<'PY'
import torch

print("torch", torch.__version__)
print("arch_list", torch.cuda.get_arch_list() if torch.cuda.is_available() else [])
for i in range(torch.cuda.device_count() if torch.cuda.is_available() else 0):
    p = torch.cuda.get_device_properties(i)
    print(i, p.name, f"cc={p.major}.{p.minor}")
PY

echo "[guard] phase0"
"${PY[@]}" -m harness phase0

echo "[guard] phase1 default"
"${PY[@]}" -m harness phase1

echo "[guard] phase2 fashionmnist batch 256"
"${PY[@]}" -m harness phase2 --dataset fashionmnist --batch 256

echo "[guard] phase3 sidecar cuda:1"
"${PY[@]}" -m harness phase3 --sidecar cuda:1 --price "P100=30" --price "RTX3090=700" --price "RTX Pro 6000 Blackwell=8000"

echo "[guard] report"
"${PY[@]}" -m harness report

echo "[guard] completed at $(date -Is)"
state "done" "benchmark_completed"
overnight-compute release --agent "$AGENT" --status done
trap - EXIT
