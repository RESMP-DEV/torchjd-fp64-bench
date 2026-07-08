"""Pytest configuration shared across the harness test suite."""

import os

# Make the harness package importable when running pytest from anywhere without
# an editable install (e.g. on a fresh CI runner). The editable install in
# pyproject also works; this is belt-and-suspenders.
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# Determinism for any test that forgets to seed explicitly.
os.environ.setdefault("PYTHONHASHSEED", "0")
