"""Device registry: enumerate CUDA devices, microbenchmark GEMM, annotate economics.

At startup we build a registry of every CUDA device present, recording name,
compute capability, memory. For each device we run an FP32 and FP64 GEMM
microbenchmark at workload-matching shapes and report achieved TFLOPS. The
sm_60 (Pascal) wheel-kernel check is enforced here: cu128/cu129 wheels dropped
Pascal, so if a P100 is present but the installed torch wheel lacks sm_60
kernels, we warn clearly, name the cu126 pin as the fix, and exclude the device
rather than crashing.

On a CPU-only host (this Mac), the registry returns an empty list and phases
that need CUDA skip gracefully. Measured numbers only — no vendor spec sheets.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor

from harness import config
from harness.cuda_timing import median_over_reps


@dataclass(frozen=True)
class DeviceRecord:
    """One row of the device registry."""

    index: int
    name: str
    compute_capability: tuple[int, int]
    memory_gib: float
    # Achieved GEMM throughput at microbenchmark shapes (median of timed reps).
    fp32_tflops: float
    fp64_tflops: float
    # sm_60 wheel-kernel support.
    sm60_supported: bool | None  # None on non-Pascal devices
    sm60_note: str
    # Native FP64:FP32 ratio annotation from KNOWN_GPUS (None if unrecognized).
    # The H2 economics hinge: 1:2 cards (Pascal/Volta salvage) deliver ~32x the
    # native FP64 throughput of 1:64 consumer/workstation silicon. Measured only
    # in the results; this field is annotation, labeled as assumption.
    fp64_ratio: float | None = None
    fp64_ratio_label: str | None = None  # "1:2", "1:64", or None
    # Economics annotations (filled in by annotate_economics).
    price_usd: float | None = None
    power_watts: float | None = None
    fp64_gflops_per_dollar: float | None = None


def _gemm_tflops(a: Tensor, b: Tensor, *, device: torch.device, dtype: torch.dtype,
                 m: int, n_chunk: int, reps: int, warmups: int) -> float:
    """Achieved TFLOPS for C = A @ B with A:[m,n_chunk], B:[n_chunk,m] => [m,m].

    FLOPs = 2 * m * n_chunk * m (multiply-adds). Returns median TFLOPS over reps.
    """
    a = a.to(device=device, dtype=dtype)
    b = b.to(device=device, dtype=dtype)

    def run() -> None:
        c = a @ b
        if device.type == "cuda":
            c.record_stream(torch.cuda.current_stream(device.index))

    med_ms = median_over_reps(run, reps=reps, warmups=warmups, device=device)
    flops = 2 * m * n_chunk * m
    return flops / (med_ms / 1000.0) / 1e12


def _check_sm60_support(device: torch.device, cc: tuple[int, int]) -> tuple[bool | None, str]:
    """If the device is Pascal (sm_60), verify the installed wheel has sm_60 kernels.

    cu128/cu129 wheels dropped Pascal; cu126 still carries it. Returns
    (supported, note). Non-Pascal devices return (None, "").
    """
    if cc != (6, 0):
        return None, ""
    # Heuristic: run a tiny fp64 GEMM on the device; if the wheel lacks sm_64
    # kernels (Pascal fp64), torch raises a CUDA error mentioning "no kernel
    # image is available for execution on the device". We catch and report.
    try:
        a = torch.randn(8, 8, device=device, dtype=torch.float64)
        b = torch.randn(8, 8, device=device, dtype=torch.float64)
        _ = a @ b
        torch.cuda.synchronize(device.index)
        return True, ""
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        if "no kernel image" in msg.lower() or "sm_60" in msg.lower():
            return (
                False,
                "Installed torch wheel lacks sm_60 kernels (cu128/cu129 dropped "
                "Pascal). Fix: reinstall with the cu126 pin, e.g. "
                "`pip install torch --index-url https://download.pytorch.org/whl/cu126`. "
                "Excluding this P100 from CUDA phases.",
            )
        return False, f"Pascal device present but a probe failed: {msg}"


def enumerate_devices() -> list[DeviceRecord]:
    """Build the device registry. Empty on CPU-only hosts."""
    if not torch.cuda.is_available():
        return []
    records: list[DeviceRecord] = []
    m_vals = config.MICROBENCH_M
    n_chunk = config.MICROBENCH_N_CHUNK
    reps = config.MICROBENCH_REPS
    warmups = config.MICROBENCH_WARMUPS
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        cc = (props.major, props.minor)
        device = torch.device("cuda", i)
        # Microbench at the largest m (512); the brief asks for shapes matching
        # the workload (m in {128,512}). We report the m=512 number as the
        # headline; m=128 is recorded in the CSV for completeness.
        a = torch.randn(m_vals[-1], n_chunk, dtype=torch.float32)
        b = torch.randn(n_chunk, m_vals[-1], dtype=torch.float32)
        try:
            fp32 = _gemm_tflops(a, b, device=device, dtype=torch.float32,
                                m=m_vals[-1], n_chunk=n_chunk, reps=reps, warmups=warmups)
        except Exception:
            fp32 = float("nan")
        try:
            fp64 = _gemm_tflops(a, b, device=device, dtype=torch.float64,
                                m=m_vals[-1], n_chunk=n_chunk, reps=reps, warmups=warmups)
        except Exception:
            fp64 = float("nan")
        sm60_ok, sm60_note = _check_sm60_support(device, cc)
        # Annotate the native FP64 ratio from KNOWN_GPUS by name + CC match.
        known = _match_known_gpu(props.name, cc)
        records.append(
            DeviceRecord(
                index=i,
                name=props.name,
                compute_capability=cc,
                memory_gib=props.total_memory / 1e9,
                fp32_tflops=fp32,
                fp64_tflops=fp64,
                sm60_supported=sm60_ok,
                sm60_note=sm60_note,
                fp64_ratio=known.fp64_ratio if known else None,
                fp64_ratio_label=known.fp64_ratio_label if known else None,
            )
        )
    return records


def annotate_economics(records: list[DeviceRecord], prices: dict[str, float],
                       power_limits: dict[str, float]) -> list[DeviceRecord]:
    """Return a new list of records with price/power/gflops-per-dollar filled in.

    Prices and power limits are matched by token containment (so 'P100' matches
    'Tesla P100-PCIE-16GB' and 'RTX 3090' matches 'NVIDIA GeForce RTX 3090').
    Power defaults to DEFAULT_POWER_LIMITS when the CLI doesn't declare one;
    unmatched devices keep price=None / power=None. gflops_per_dollar is computed
    only when a price is available and the fp64 measurement is finite.
    """
    # CLI overrides take precedence; defaults fill the gaps.
    power_table = {**config.DEFAULT_POWER_LIMITS, **power_limits}
    out: list[DeviceRecord] = []
    for r in records:
        price = _match(prices, r.name)
        power = _match(power_table, r.name)
        gfpd = None
        if price is not None and price > 0 and r.fp64_tflops == r.fp64_tflops:  # finite check (NaN != NaN)
            gfpd = r.fp64_tflops * 1000.0 / price
        out.append(
            DeviceRecord(
                **{**r.__dict__,
                   "price_usd": price,
                   "power_watts": power,
                   "fp64_gflops_per_dollar": gfpd,
                   }
            )
        )
    return out


def _tokens(s: str) -> list[str]:
    """Tokenize a device name / key for matching: lowercase alnum tokens."""
    import re

    return [t for t in re.split(r"[^a-z0-9]+", s.lower()) if t]


def _match(table: dict[str, float], name: str) -> float | None:
    """Find a price/power for a device name by token containment.

    A key matches if *every* token of the key appears as a token in the device
    name (so key "RTX 3090" matches "NVIDIA GeForce RTX 3090", and key "RTX Pro
    6000 Blackwell" matches "NVIDIA RTX Pro 6000 Blackwell"). Among multiple
    matches, the one with the most tokens wins (most specific), then longest
    key as a tiebreaker. This is more robust than substring matching for
    multi-word GPU names.
    """
    name_tokens = set(_tokens(name))
    best_key = None
    best_score: tuple[int, int] = (-1, -1)  # (token-count, key-length)
    for key in table:
        key_tokens = _tokens(key)
        if all(tok in name_tokens for tok in key_tokens):
            score = (len(key_tokens), len(key))
            if score > best_score:
                best_score = score
                best_key = key
    return table[best_key] if best_key is not None else None


def _match_known_gpu(name: str, cc: tuple[int, int]) -> config.KnownGpu | None:
    """Match a detected device name against KNOWN_GPUS, validating by CC.

    Token containment picks a candidate key; we additionally require the
    candidate's compute capability to match what the registry detected, so that
    "RTX 6000"-style names don't collide across generations (Ada sm_89 vs
    Blackwell sm_120). Without the CC check, a future "RTX 6000" entry for Ada
    would silently mis-annotate a Blackwell card (or vice versa). The ratio is
    annotation-only — the measured fp64/fp32 in DeviceRecord is the ground truth
    used for economics, not this annotation.
    """
    name_tokens = set(_tokens(name))
    best_key = None
    best_score: tuple[int, int] = (-1, -1)
    for key in config.KNOWN_GPUS:
        key_tokens = _tokens(key)
        if all(tok in name_tokens for tok in key_tokens) and config.KNOWN_GPUS[key].cc == cc:
            score = (len(key_tokens), len(key))
            if score > best_score:
                best_score = score
                best_key = key
    return config.KNOWN_GPUS[best_key] if best_key is not None else None


def format_registry_table(records: list[DeviceRecord]) -> str:
    """Human-readable table for the report."""
    if not records:
        return "_(no CUDA devices; CPU-only host)_"
    header = (
        "| idx | device | cc | mem(GiB) | fp32 TFLOPS | fp64 TFLOPS | fp64 ratio | sm60 | "
        "price($) | TDP(W) | fp64 GFLOPS/$ |"
    )
    sep = "|---|---|---|---|---|---|---|---|---|---|---|"
    rows = [header, sep]
    for r in records:
        rows.append(
            "| {idx} | {name} | {cc} | {mem:.1f} | {f32} | {f64} | {ratio} | {sm60} | {price} | {tdp} | {gfpd} |".format(
                idx=r.index,
                name=r.name,
                cc=f"{r.compute_capability[0]}.{r.compute_capability[1]}",
                mem=r.memory_gib,
                f32=_fmt(r.fp32_tflops),
                f64=_fmt(r.fp64_tflops),
                ratio=r.fp64_ratio_label or "-",
                sm60=_fmt_sm60(r),
                price=_fmt_money(r.price_usd),
                tdp=_fmt_int(r.power_watts),
                gfpd=_fmt(r.fp64_gflops_per_dollar),
            )
        )
    return "\n".join(rows)


def _fmt(x: float | None) -> str:
    if x is None:
        return "-"
    if x != x:  # NaN
        return "n/a"
    return f"{x:.1f}"


def _fmt_money(x: float | None) -> str:
    if x is None:
        return "-"
    return f"{x:.0f}"


def _fmt_int(x: float | None) -> str:
    if x is None:
        return "-"
    return f"{x:.0f}"


def _fmt_sm60(r: DeviceRecord) -> str:
    if r.sm60_supported is None:
        return "n/a"
    if r.sm60_supported:
        return "ok"
    return "**FAIL**"


__all__ = [
    "DeviceRecord",
    "enumerate_devices",
    "annotate_economics",
    "format_registry_table",
]
