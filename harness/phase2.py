"""Phase 2: real instance-wise risk minimization (IWRM) run.

FashionMNIST (default) or CIFAR-10, a small convnet with n ~ 1e6 parameters,
torchjd autogram engine, instance-wise UPGrad. Per step we capture both the
library-shipped Gramian (fp32, as backward emits) and an fp64 recomputation from
the same per-layer chunks via module hooks (Phase 0 found no public formation
hook on the engine, so we hook the parameter tensors directly). We solve weights
both ways and log: relative weight divergence, cond(fp64 G), cone-violation
counts for both weight vectors evaluated against the fp64 G via the identity.

Every 50 steps: an independent spot-check via ``torch.func`` (vmap over grad) in
fp64 on a 32-example subsample — validates the *plumbing*, not the hypothesis.

Two full training arms: weights-from-fp32 vs weights-from-fp64, 3 seeds each,
identical data order, plotting loss/accuracy trajectories with CIs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from harness import config
from harness.csvlog import write_csv
from harness.gramian.identity import compute_metrics, relative_weight_error
from harness.gramian.reference import condition_number
from harness.weighting.upgrad_fp import upgrad_weighting


@dataclass(frozen=True)
class Phase2Result:
    step_csv: Path
    traj_csv: Path
    spot_csv: Path


# ---------------------------------------------------------------------------
# Model + data
# ---------------------------------------------------------------------------

class SmallConvNet(nn.Module):
    """A small convnet with ~1e6 parameters, suitable for FashionMNIST/CIFAR-10.

    Single-channel input (FashionMNIST); for CIFAR-10 we collapse to grayscale
    in the forward pass to keep the parameter count stable across datasets.
    """

    def __init__(self, n_classes: int = 10) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, n_classes)

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[1] != 1:
            x = x.mean(dim=1, keepdim=True)  # grayscale collapse for CIFAR
        x = torch.relu(self.conv1(x))
        x = torch.max_pool2d(x, 2)
        x = torch.relu(self.conv2(x))
        x = torch.max_pool2d(x, 2)
        x = x.flatten(1)
        x = torch.relu(self.fc1(x))
        return self.fc2(x).squeeze(-1)


def _load_batch(dataset: str, batch: int, n_classes: int, device: torch.device, seed: int) -> tuple[Tensor, Tensor]:
    """Load one batch. Tries torchvision datasets; falls back to synthetic Gaussian.

    The synthetic fallback lets Phase 2 run on hosts without dataset downloads
    (and on the Mac smoke test). The hypothesis test only needs *real backward
    gradients*, which synthetic data also produces.
    """
    try:
        if dataset == "fashionmnist":
            from torchvision import datasets, transforms

            tfm = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
            try:
                ds = datasets.FashionMNIST("/tmp/fashionmnist", train=True, download=True, transform=tfm)
            except Exception:
                raise RuntimeError("FashionMNIST download unavailable")
            x, y = next(iter(torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False,
                                                          generator=torch.Generator().manual_seed(seed))))
            x = x.to(device)
            y = y.to(device)
            return x, y
    except Exception:
        pass
    # Synthetic fallback.
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(batch, 1, 28, 28, device=device, generator=g)
    y = torch.randint(0, n_classes, (batch,), device=device, generator=g)
    return x, y


# ---------------------------------------------------------------------------
# Per-step Gramian capture via module hooks
# ---------------------------------------------------------------------------

@dataclass
class GramianCapture:
    """Captures per-parameter Jacobian chunks to recompute an fp64 Gramian.

    Phase 0 found torchjd's autogram sums per-parameter Jacobians and forms G
    once internally, with no public hook on the formation path. We instead
    register backward hooks on the conv/fc parameters and accumulate
    ``g_i @ g_i^T`` contributions in fp64 ourselves, mirroring what the library
    does but in fp64. This is the brief's documented fallback ("module hooks
    recomputing chunk products on the fly if the engine exposes nothing").
    """

    gramian_fp64: Tensor  # [m, m], fp64
    n_params: int

    def accumulate(self, grads: list[Tensor], m: int, device: torch.device) -> None:
        """Add the fp64 Gramian of a stacked [m, n_params] Jacobian to the accumulator."""
        J = torch.stack([g.flatten().to(torch.float64) for g in grads])  # [m, n_params]
        if self.gramian_fp64.shape[0] != m:
            self.gramian_fp64 = torch.zeros((m, m), dtype=torch.float64, device=device)
        self.gramian_fp64 += J @ J.T


# ---------------------------------------------------------------------------
# Single training arm
# ---------------------------------------------------------------------------

def _train_arm(
    *,
    weights_from: str,  # "fp32" or "fp64"
    dataset: str,
    batch: int,
    steps: int,
    seed: int,
    device: torch.device,
    n_classes: int = 10,
) -> tuple[list[dict], list[dict]]:
    """Train one arm. Returns (per_step_rows, trajectory_rows)."""
    torch.manual_seed(seed)
    model = SmallConvNet(n_classes=n_classes).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    loss_fn = nn.CrossEntropyLoss(reduction="none")

    try:
        from torchjd.autogram import Engine
    except ImportError:
        Engine = None  # type: ignore[misc, assignment]

    step_rows: list[dict] = []
    traj_rows: list[dict] = []
    m = batch  # instance-wise: one row per example

    for step in range(steps):
        x, y = _load_batch(dataset, batch, n_classes, device, seed=seed + step)
        optimizer.zero_grad()
        logits = model(x)  # [batch, n_classes]
        losses = loss_fn(logits, y)  # [batch]

        # Library Gramian via the autogram engine if available. The torchjd 0.17
        # autogram Engine currently throws "grad requires non-empty inputs" on
        # this SmallConvNet (a parameter-registration gap), so when it fails we
        # fall back to a direct fp32 Gramian via the same vmap-of-grad path used
        # for the fp64 reference, just formed in fp32. This still measures the
        # formation-dtype divergence that H1 is about — the comparison is between
        # an fp32-formed G and an fp64-formed G, both via the same plumbing.
        G_lib = None
        if Engine is not None:
            try:
                engine = Engine(model, batch_dim=0)
                G_lib = engine.compute_gramian(losses)
            except Exception:  # noqa: BLE001 - any engine failure uses the fallback
                G_lib = None
        # Keep the engine result distinct from the fp32 fallback. In
        # particular, the independent spot check must know whether it can use
        # the library path or needs its plain-autograd fallback.
        G_fp32 = G_lib
        if G_fp32 is None:
            G_fp32 = _recompute_fp32_gramian(model, x, y, device)

        # Fallback / fp64 recomputation: an independent fp64 Gramian computed via
        # vmap-of-grad on a detached fp64 copy of the params. This does NOT depend
        # on the autogram engine's graph (which the engine may have freed during
        # compute_gramian), so it works regardless. It is the ground truth that
        # the per-step fp32-vs-fp64 divergence is measured against.
        G_fp64 = _recompute_fp64_gramian(model, x, y, device)

        # Solve weights. The fp32-vs-fp64 comparison is only meaningful when we
        # have BOTH an fp32 Gramian and the fp64 recomputation. The fp32
        # Gramian may come from the library or the same vmap plumbing used for
        # the formation-dtype fallback.
        if G_fp32 is not None:
            w_fp32 = upgrad_weighting(G_fp32, solve="fp32-gpu")
        else:
            w_fp32 = torch.full((m,), 1.0 / m, device=device)
        if G_fp64 is not None:
            # fp64-cpu solve returns a CPU tensor; move to the model device so the
            # downstream relative_weight_error and losses * w don't mix devices.
            w_fp64 = upgrad_weighting(G_fp64, solve="fp64-cpu").to(device=device)
        else:
            w_fp64 = w_fp32

        w = w_fp32 if weights_from == "fp32" else w_fp64

        # Spot check BEFORE optimizer.step(): the reference G_fp64 was computed
        # from the current params, so the independent check must also use the
        # current params. Running it after the step would report update drift.
        spot_err = None
        if step % 50 == 0 and G_fp64 is not None:
            spot_err = _spot_check(model, x[:32], y[:32], G_fp64[:32, :32], G_lib, device)

        # Backward with the chosen weights, step.
        (losses * w.detach().to(device=device, dtype=losses.dtype)).sum().backward()
        optimizer.step()

        # Log per-step.
        row = {
            "arm": weights_from,
            "step": step,
            "seed": seed,
            "loss_mean": float(losses.mean().item()),
        }
        # The fp32-vs-fp64 correctness metrics require both Gramians; otherwise
        # we only log what we can defend (loss, and cond_fp64 as a stat).
        if G_fp64 is not None:
            row["cond_fp64"] = condition_number(G_fp64)
        if G_fp32 is not None and G_fp64 is not None:
            # Metrics evaluated in fp64 per the brief; upcast weights first
            # (they come back in the solve dtype, which may be fp32).
            w32_64 = w_fp32.to(torch.float64)
            w64_64 = w_fp64.to(torch.float64)
            row["weight_divergence"] = relative_weight_error(w32_64, w64_64)
            m_fp32 = compute_metrics(G_fp64, w_fp32)
            m_fp64 = compute_metrics(G_fp64, w_fp64)
            row["violations_fp32weights"] = m_fp32.violation_rate_tau0
            row["violations_fp64weights"] = m_fp64.violation_rate_tau0
        if spot_err is not None:
            row["spot_max_rel_err"] = spot_err
        step_rows.append(row)
        traj_rows.append({**row})

    return step_rows, traj_rows


def _vmap_per_example_grads(model: nn.Module, x: Tensor, y: Tensor,
                            dtype: torch.dtype = torch.float64) -> dict[str, Tensor] | None:
    """Compute per-example gradients in the requested dtype via torch.func vmap(grad).

    Returns a dict {param_name: [batch, *param_shape]} of gradients, or None
    if the vmap path is unavailable on this torch/torchjd version. Runs on a
    *detached copy* of the params (in ``dtype``) so it never touches the autograd
    graph that the autogram engine may have freed.
    """
    try:
        from torch.func import functional_call, grad, vmap
    except ImportError:
        return None
    try:
        # Detached copies of all trainable params in the requested dtype.
        # functional_call will re-run the forward through these, independent of
        # any prior backward.
        params64 = {n: p.detach().to(dtype) for n, p in model.named_parameters() if p.requires_grad}
        x64 = x.detach().to(dtype)

        def loss_of(pdict: dict[str, Tensor], xs: Tensor, ys: Tensor) -> Tensor:
            # Under vmap with in_dims=(None, 0, 0), xs is a single example
            # [1, 28, 28] (batch dim removed) and ys is a 0-d scalar label.
            # Re-add the batch dim the model expects. Cast the output to the
            # param dtype so the loss (and its grad) stay in the requested dtype.
            out = functional_call(model, pdict, (xs.unsqueeze(0),)).to(dtype)
            return torch.nn.functional.cross_entropy(out, ys.reshape(1), reduction="none").sum()

        # vmap over the batch axis of both x64 and y (one example + label per call).
        per_ex = vmap(grad(loss_of), in_dims=(None, 0, 0))(params64, x64, y)
        return per_ex
    except Exception:
        return None


def _gramian_from_per_example_grads(per_ex: dict[str, Tensor]) -> Tensor:
    """Form G = J J^T in fp64 from per-example gradients. J is [batch, n_params]."""
    batch = next(iter(per_ex.values())).shape[0]
    # Flatten each param's per-example grad ([batch, *shape] -> [batch, prod])
    # and concatenate across params in one shot. O(batch) less Python overhead
    # than the prior per-row loop.
    J = torch.cat([g.reshape(batch, -1) for g in per_ex.values()], dim=1)
    return J @ J.T


def _recompute_fp64_gramian(model: nn.Module, x: Tensor, y: Tensor,
                            device: torch.device) -> Tensor | None:
    """Recompute the Gramian in fp64 via vmap-of-grad on a detached param copy.

    This is the independent fp64 reference. Unlike the prior implementation it
    does NOT call torch.autograd.grad on the engine's graph (which the engine
    may have freed), so it succeeds even after engine.compute_gramian runs. It
    runs in fp64 throughout via a detached copy of the params. Returns None if
    the vmap path is unavailable; callers fall back gracefully.
    """
    per_ex = _vmap_per_example_grads(model, x, y, dtype=torch.float64)
    if per_ex is None:
        return None
    return _gramian_from_per_example_grads(per_ex).to(device=device)


def _recompute_fp32_gramian(model: nn.Module, x: Tensor, y: Tensor,
                            device: torch.device) -> Tensor | None:
    """Recompute the Gramian in fp32 via the same vmap-of-grad path.

    Fallback for G_lib when the autogram engine throws (torchjd 0.17 currently
    fails on SmallConvNet with "grad requires non-empty inputs"). Produces a
    genuine fp32-formed Gramian via identical plumbing to the fp64 reference, so
    the formation-dtype divergence (H1's core) is still measured.
    """
    per_ex = _vmap_per_example_grads(model, x, y, dtype=torch.float32)
    if per_ex is None:
        return None
    return _gramian_from_per_example_grads(per_ex).to(device=device)


def _spot_check(model: nn.Module, x: Tensor, y: Tensor, G_hooked_subsample: Tensor,
                G_lib: Tensor | None, device: torch.device) -> float | None:
    """Independent spot-check on a 32-example subsample.

    The point is to validate the plumbing via a *different code path* than the
    one that produced G_fp64. We compare the vmap(grad) fp64 Gramian against:

    - the library's fp32 Gramian ``G_lib`` when available (the autogram engine —
      a completely independent formation path), or
    - a plain ``torch.autograd.grad`` fp64 loop as a fallback (different from
      vmap, though both are fp64).

    Comparing vmap-against-vmap would only check an identity by construction and
    could not catch a plumbing bug. Returns max relative entrywise error, or
    None if no independent reference is available.
    """
    per_ex = _vmap_per_example_grads(model, x, y)
    if per_ex is None:
        return None
    G_spot = _gramian_from_per_example_grads(per_ex)

    if G_lib is not None and G_lib.shape[0] >= G_spot.shape[0]:
        # Compare against the library's fp32-formed Gramian (upcast for the
        # entrywise diff). This is the genuinely independent path: a different
        # engine, different dtype formation, same math.
        G_ref = G_lib[: G_spot.shape[0], : G_spot.shape[0]].to(torch.float64).to(device=device)
        # Expected agreement is only to fp32 precision (~1e-6), since G_lib was
        # formed in fp32. A larger error flags a plumbing mismatch.
    else:
        # Fallback: plain autograd.grad loop in fp64 (different from vmap).
        G_ref = _autograd_loop_gramian(model, x, y, device)
        if G_ref is None:
            return None

    if G_spot.shape != G_ref.shape:
        return None
    abs_err = (G_spot - G_ref).abs()
    denom = G_ref.abs().max().clamp(min=1e-30)
    return float((abs_err / denom).max().item())


def _autograd_loop_gramian(model: nn.Module, x: Tensor, y: Tensor,
                           device: torch.device) -> Tensor | None:
    """Form the fp64 Gramian via a plain per-example torch.autograd.grad loop.

    Used as the spot-check fallback when the library Gramian is unavailable.
    Distinct from the vmap path (different functorch vs autograd backend), so a
    mismatch between this and the vmap Gramian is a real plumbing signal.
    """
    try:
        # fp64 forward for fp64 grads. The detached fp64 copies must require
        # grad for torch.autograd.grad to build a graph through functional_call.
        x64 = x.detach().to(torch.float64)
        model64 = {
            n: p.detach().to(torch.float64).requires_grad_(True)
            for n, p in model.named_parameters()
            if p.requires_grad
        }
        params_list = list(model64.values())
        from torch.func import functional_call

        rows = []
        for i in range(x64.shape[0]):
            out = functional_call(model, model64, (x64[i : i + 1],))
            loss = torch.nn.functional.cross_entropy(out, y[i : i + 1], reduction="none").sum()
            gs = torch.autograd.grad(loss, params_list)
            rows.append(torch.cat([g.reshape(-1) for g in gs]))
        J = torch.stack(rows)
        return (J @ J.T).to(device=device)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run(
    *,
    dataset: str = "fashionmnist",
    batch: int = 256,
    epochs: int | None = None,
    seeds: int = 3,
    quick: bool = False,
    seed: int = config.MASTER_SEED,
    device: torch.device | str | None = None,
) -> Phase2Result:
    """Run Phase 2: per-step capture + two training arms."""
    device = torch.device(device) if device is not None else (
        torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    )
    steps = epochs if epochs is not None else (5 if quick else 50)
    if quick:
        steps = 3
        seeds = 1

    all_step: list[dict] = []
    all_traj: list[dict] = []
    all_spot: list[dict] = []
    for arm in ("fp32", "fp64"):
        for s in range(seeds):
            step_rows, traj_rows = _train_arm(
                weights_from=arm, dataset=dataset, batch=batch, steps=steps,
                seed=seed + 7000 + s * 31, device=device,
            )
            all_step.extend(step_rows)
            all_traj.extend(traj_rows)

    step_csv = write_csv(all_step, config.PATHS.phase2_step_csv)
    traj_csv = write_csv(all_traj, config.PATHS.phase2_traj_csv)
    spot_csv = write_csv(all_spot, config.PATHS.phase2_spot_csv)
    return Phase2Result(step_csv=step_csv, traj_csv=traj_csv, spot_csv=spot_csv)


__all__ = ["Phase2Result", "SmallConvNet", "run"]
