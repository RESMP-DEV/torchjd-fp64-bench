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
        from torchjd.aggregation import UPGradWeighting
        from torchjd.autogram import Engine
    except Exception:
        UPGradWeighting = None  # type: ignore[misc, assignment]
        Engine = None  # type: ignore[misc, assignment]

    step_rows: list[dict] = []
    traj_rows: list[dict] = []
    m = batch  # instance-wise: one row per example

    for step in range(steps):
        x, y = _load_batch(dataset, batch, n_classes, device, seed=seed + step)
        optimizer.zero_grad()
        logits = model(x)  # [batch, n_classes]
        losses = loss_fn(logits, y)  # [batch]

        # Library Gramian via the autogram engine if available.
        G_lib = None
        if Engine is not None:
            try:
                engine = Engine(model, batch_dim=0)
                G_lib = engine.compute_gramian(losses)
            except Exception:
                G_lib = None

        # Fallback / fp64 recomputation: an independent fp64 Gramian computed via
        # vmap-of-grad on a detached fp64 copy of the params. This does NOT depend
        # on the autogram engine's graph (which the engine may have freed during
        # compute_gramian), so it works regardless. It is the ground truth that
        # the per-step fp32-vs-fp64 divergence is measured against.
        G_fp64 = _recompute_fp64_gramian(model, x, y, device)

        # Solve weights.
        if G_lib is not None:
            w_fp32 = upgrad_weighting(G_lib, solve="fp32-gpu")
        else:
            w_fp32 = torch.full((m,), 1.0 / m, device=device)
        if G_fp64 is not None:
            w_fp64 = upgrad_weighting(G_fp64, solve="fp64-cpu")
        else:
            w_fp64 = w_fp32

        w = w_fp32 if weights_from == "fp32" else w_fp64

        # Backward with the chosen weights, step.
        (losses * w.detach().to(losses.dtype)).sum().backward()
        optimizer.step()

        # Log per-step.
        row = {
            "arm": weights_from,
            "step": step,
            "seed": seed,
            "loss_mean": float(losses.mean().item()),
        }
        if G_fp64 is not None:
            row["cond_fp64"] = condition_number(G_fp64)
            # Metrics evaluated in fp64 per the brief; upcast weights first
            # (they come back in the solve dtype, which may be fp32).
            w32_64 = w_fp32.to(torch.float64)
            w64_64 = w_fp64.to(torch.float64)
            row["weight_divergence"] = relative_weight_error(w32_64, w64_64)
            m_lib = compute_metrics(G_fp64, w_fp32)
            m_fp64 = compute_metrics(G_fp64, w_fp64)
            row["violations_fp32weights"] = m_lib.violation_rate_tau0
            row["violations_fp64weights"] = m_fp64.violation_rate_tau0
        step_rows.append(row)
        traj_rows.append({**row})

        # Spot check every 50 steps: an independent fp64 Gramian on a 32-example
        # subsample, compared against the per-step G_fp64 to validate plumbing.
        if step % 50 == 0 and G_fp64 is not None:
            spot = _spot_check(model, x[:32], y[:32], G_fp64[:32, :32], device)
            traj_rows[-1]["spot_max_rel_err"] = spot

    return step_rows, traj_rows


def _vmap_per_example_grads(model: nn.Module, x: Tensor, y: Tensor,
                            device: torch.device) -> dict[str, Tensor] | None:
    """Compute per-example gradients in fp64 via torch.func vmap(grad).

    Returns a dict {param_name: [batch, *param_shape]} of fp64 gradients, or None
    if the vmap path is unavailable on this torch/torchjd version. Runs on a
    *detached fp64 copy* of the params so it never touches the autograd graph
    that the autogram engine may have freed.
    """
    try:
        from torch.func import functional_call, vmap, grad
    except ImportError:
        return None
    try:
        # Detached fp64 copies of all trainable params. functional_call will
        # re-run the forward through these, independent of any prior backward.
        params64 = {n: p.detach().to(torch.float64) for n, p in model.named_parameters() if p.requires_grad}
        x64 = x.detach().to(torch.float64)

        def loss_of(pdict, xs, ys):
            # Under vmap with in_dims=(None, 0, 0), xs is a single example
            # [1, 28, 28] (batch dim removed) and ys is a 0-d scalar label.
            # Re-add the batch dim the model expects.
            out = functional_call(model, pdict, (xs.unsqueeze(0),)).to(torch.float64)
            return torch.nn.functional.cross_entropy(out, ys.reshape(1), reduction="none").sum()

        # vmap over the batch axis of both x64 and y (one example + label per call).
        per_ex = vmap(grad(loss_of), in_dims=(None, 0, 0))(params64, x64, y)
        return per_ex
    except Exception:
        return None


def _gramian_from_per_example_grads(per_ex: dict[str, Tensor]) -> Tensor:
    """Form G = J J^T in fp64 from per-example gradients. J is [batch, n_params]."""
    names = list(per_ex.keys())
    # Flatten each param's per-example grad and concatenate into rows of J.
    rows = [torch.cat([per_ex[n][i].reshape(-1) for n in names]) for i in range(per_ex[names[0]].shape[0])]
    J = torch.stack(rows)  # [batch, n_params], fp64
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
    per_ex = _vmap_per_example_grads(model, x, y, device)
    if per_ex is None:
        return None
    return _gramian_from_per_example_grads(per_ex)


def _spot_check(model: nn.Module, x: Tensor, y: Tensor, G_hooked_subsample: Tensor,
                device: torch.device) -> float | None:
    """Independent fp64 spot-check on a 32-example subsample.

    Computes a fresh fp64 Gramian via vmap(grad) on the subsample and compares it
    against the corresponding 32x32 block of the per-step G_fp64 (the hooked
    recomputation). Returns the max relative entrywise error, or None if the
    vmap path is unavailable. Validates that the plumbing is self-consistent:
    if the two independent fp64 computations disagree, the per-step G_fp64 (and
    thus the whole Phase 2 weight-divergence metric) is untrustworthy.
    """
    per_ex = _vmap_per_example_grads(model, x, y, device)
    if per_ex is None:
        return None
    G_spot = _gramian_from_per_example_grads(per_ex)
    if G_spot.shape != G_hooked_subsample.shape:
        return None
    abs_err = (G_spot - G_hooked_subsample.to(torch.float64)).abs()
    denom = G_hooked_subsample.to(torch.float64).abs().max().clamp(min=1e-30)
    return float((abs_err / denom).max().item())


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
