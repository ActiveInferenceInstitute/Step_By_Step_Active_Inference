"""Locate the data tree: a source checkout, or the copy shipped inside the wheel."""

from __future__ import annotations

from pathlib import Path


def repository_root() -> Path:
    """Return the checkout root, or the packaged data directory in an installed wheel."""
    module = Path(__file__).resolve()
    packaged = module.parent / "_data"
    if (packaged / "catalog").is_dir():
        return packaged
    return module.parents[2]


def source_checkout() -> bool:
    """Return whether the package runs from a source checkout rather than a wheel."""
    root = repository_root()
    return (
        root == Path(__file__).resolve().parents[2]
        and (root / "pyproject.toml").is_file()
        and (root / "catalog").is_dir()
    )
