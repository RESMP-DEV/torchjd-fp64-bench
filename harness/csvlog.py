"""CSV logging helpers.

The brief mandates "Every figure is backed by a CSV." We use pandas for write
and append; each phase owns its own CSV(s) with a stable schema so the report
builder and tests can locate columns by name.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping

import pandas as pd


def write_csv(rows: Iterable[Mapping], path: Path | str) -> Path:
    """Write an iterable of dict rows to a CSV. Returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(list(rows))
    df.to_csv(path, index=False)
    return path


def append_csv(rows: Iterable[Mapping], path: Path | str) -> Path:
    """Append rows to a CSV, creating it with headers if absent."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(list(rows))
    header = not path.exists()
    df.to_csv(path, index=False, mode="a", header=header)
    return path


def read_csv(path: Path | str) -> pd.DataFrame:
    """Read a CSV produced by this harness."""
    return pd.read_csv(path)


__all__ = ["write_csv", "append_csv", "read_csv"]
