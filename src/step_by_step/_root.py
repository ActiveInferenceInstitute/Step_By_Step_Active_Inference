"""Locate the data tree: a source checkout, or the copy shipped inside the wheel."""

from __future__ import annotations

from pathlib import Path


def repository_root() -> Path:
    """Return the checkout root, or the packaged data directory in an installed wheel."""
    checkout = Path(__file__).resolve().parents[2]
    if (checkout / "catalog").is_dir():
        return checkout
    packaged = Path(__file__).resolve().parent / "_data"
    if (packaged / "catalog").is_dir():
        return packaged
    return checkout
