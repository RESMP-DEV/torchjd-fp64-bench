"""Entry point so `python -m harness` works.

Mirrors the click group defined in :mod:`harness.cli`.
"""

from harness.cli import cli


if __name__ == "__main__":
    cli()
