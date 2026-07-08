"""Dtype guards. The brief mandates "no silent dtype casts anywhere: assert
dtypes at function boundaries." Every arm of Phase 1 is distinguished *only* by
dtype, so an accidental cast would silently turn arm (C) into arm (A) and
invalidate the whole study. These helpers make every cast explicit and every
boundary assert the expected dtype.
"""

from __future__ import annotations

from typing import Iterable

import torch
from torch import Tensor

#: Canonical names for the two working dtypes. Used as CSV column values so the
#: report and plots can slice by dtype without parsing torch dtypes.
FP32 = "fp32"
FP64 = "fp64"

_DTYPE_NAMES = {
    torch.float32: FP32,
    torch.float64: FP64,
    "fp32": torch.float32,
    "float32": torch.float32,
    "fp64": torch.float64,
    "float64": torch.float64,
}


def to_dtype(name: str) -> torch.dtype:
    """Map a canonical name string to a torch dtype."""
    try:
        return _DTYPE_NAMES[name]
    except KeyError:
        raise ValueError(f"Unknown dtype name {name!r}; expected one of {FP32, FP64}") from None


def name_of(dtype: torch.dtype) -> str:
    """Map a torch dtype to its canonical name string."""
    try:
        return _DTYPE_NAMES[dtype]
    except KeyError:
        raise ValueError(f"Unsupported dtype {dtype!r}; only float32/float64 are used.") from None


def assert_dtype(tensor: Tensor, expected: str | torch.dtype | Iterable[torch.dtype], *, name: str) -> None:
    """Assert that ``tensor`` has one of the expected dtypes.

    Raises ``TypeError`` (never a silent pass) if the dtype is wrong. Call this
    at every function boundary where a specific dtype is assumed, per the brief.
    """
    if isinstance(expected, str):
        allowed = (to_dtype(expected),)
    elif isinstance(expected, torch.dtype):
        allowed = (expected,)
    else:
        allowed = tuple(expected)
    if tensor.dtype not in allowed:
        names = ", ".join(name_of(d) for d in allowed)
        raise TypeError(
            f"{name} must be dtype(s) {names}, got {name_of(tensor.dtype)}. "
            f"A silent cast would corrupt an experimental arm; refusing."
        )


def cast_to(tensor: Tensor, name: str, *, why: str) -> Tensor:
    """Explicit upcast. ``why`` is recorded nowhere programmatically but forces
    the caller to justify the cast at the call site — a documentation lever
    against accidental casts. Use ``.to(dtype)`` directly only inside the
    formation-arm implementations; everywhere else prefer this.
    """
    del why  # documentation-only; the call-site string is the point
    target = to_dtype(name)
    assert_dtype(tensor, (torch.float32, torch.float64), name="cast_to input")
    return tensor.to(target)


def fp64(tensor: Tensor) -> Tensor:
    """Explicit upcast to float64. Use this for every metric evaluation: the
    brief mandates "evaluate all correctness metrics in fp64."
    """
    return tensor.to(torch.float64)


__all__ = [
    "FP32",
    "FP64",
    "to_dtype",
    "name_of",
    "assert_dtype",
    "cast_to",
    "fp64",
]
