"""Focused regressions for Phase 2 Gramian source handling."""

from __future__ import annotations

import torch

from harness import phase2


def test_fp32_fallback_does_not_masquerade_as_library_gramian(monkeypatch):
    """An Engine failure must leave the independent library result absent."""
    from torchjd import autogram

    class FailingEngine:
        def __init__(self, *_args, **_kwargs):
            pass

        def compute_gramian(self, _losses):
            raise RuntimeError("synthetic engine failure")

    device = torch.device("cpu")
    x = torch.randn(2, 1, 28, 28)
    y = torch.tensor([0, 1])
    fp32_fallback = torch.eye(2, dtype=torch.float32)
    fp64_reference = torch.eye(2, dtype=torch.float64)
    weighting_inputs: list[torch.Tensor] = []
    spot_library_inputs: list[torch.Tensor | None] = []

    monkeypatch.setattr(autogram, "Engine", FailingEngine)
    monkeypatch.setattr(phase2, "_load_batch", lambda *_args, **_kwargs: (x, y))
    monkeypatch.setattr(
        phase2,
        "_recompute_fp32_gramian",
        lambda *_args, **_kwargs: fp32_fallback,
    )
    monkeypatch.setattr(
        phase2,
        "_recompute_fp64_gramian",
        lambda *_args, **_kwargs: fp64_reference,
    )

    def fake_weighting(gramian, **_kwargs):
        weighting_inputs.append(gramian)
        return torch.full((2,), 0.5, dtype=gramian.dtype, device=gramian.device)

    def fake_spot_check(_model, _x, _y, _fp64, library_gramian, _device):
        spot_library_inputs.append(library_gramian)
        return 0.0

    monkeypatch.setattr(phase2, "upgrad_weighting", fake_weighting)
    monkeypatch.setattr(phase2, "_spot_check", fake_spot_check)

    step_rows, _ = phase2._train_arm(
        weights_from="fp32",
        dataset="synthetic",
        batch=2,
        steps=1,
        seed=0,
        device=device,
    )

    assert weighting_inputs == [fp32_fallback, fp64_reference]
    assert spot_library_inputs == [None]
    assert "weight_divergence" in step_rows[0]
    assert "violations_fp32weights" in step_rows[0]
