"""Package a verified manuscript build for release without a CI runner."""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

LOG = logging.getLogger(__name__)


def _unique_manifest_members(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    members: dict[str, Any] = {}
    for name, value in pairs:
        if name in members:
            raise ValueError(f"Duplicate build manifest member: {name!r}")
        members[name] = value
    return members


def _asset_path(bundle: Path, relative: str) -> Path:
    name = PurePosixPath(relative)
    if name.is_absolute() or ".." in name.parts or "\\" in relative or name.as_posix() != relative:
        raise ValueError(f"Invalid manifest path {relative!r}")
    path = bundle.joinpath(*name.parts)
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError(f"Invalid bundle file {relative!r}")
    return path


def _write_entry(archive: ZipFile, name: str, data: bytes) -> None:
    info = ZipInfo(f"step-by-step-gnn/{name}", date_time=(2022, 2, 4, 0, 0, 0))
    info.external_attr = 0o100644 << 16
    archive.writestr(info, data, compress_type=ZIP_DEFLATED)


def write_verified_zip(bundle: Path, destination: Path) -> int:
    """Verify every manifested file and atomically write a deterministic ZIP."""
    bundle = bundle.resolve(strict=True)
    manifest_name = "artifacts.json"
    manifest_bytes = _asset_path(bundle, manifest_name).read_bytes()
    manifest = json.loads(manifest_bytes, object_pairs_hook=_unique_manifest_members)
    files = manifest.get("files", {}) if isinstance(manifest, dict) else None
    if not isinstance(files, dict):
        raise ValueError("The build manifest's file list must map paths to checksums")  # noqa: TRY004
    required = {"pdf/step-by-step-active-inference.pdf", "web/index.html", "render.json"}
    schema = manifest.get("schema")
    if (
        type(schema) is not int
        or schema != 1
        or manifest.get("rendered") is not True
        or not required <= files.keys()
    ):
        raise ValueError("Package requires a complete rendered manuscript bundle")
    if not manifest.get("revision"):
        raise ValueError("Package requires a bundle built from a Git revision")
    if manifest.get("source_clean") is not True:
        state = (
            "with uncommitted or untracked files"
            if manifest.get("source_clean") is False
            else "without a completed `git status` check"
        )
        raise ValueError(
            "Package requires a bundle built from committed sources; "
            f"this one was built {state} on {manifest['revision']}"
        )
    if manifest_name in files:
        raise ValueError("The build manifest cannot include itself")
    present = {
        path.relative_to(bundle).as_posix()
        for path in bundle.rglob("*")
        if path.is_file() and not path.is_symlink()
    }
    if extra := sorted(present - files.keys() - {manifest_name}):
        LOG.warning(
            "Leaving %d unlisted file(s) out of the archive, starting with %s", len(extra), extra[0]
        )
    destination = destination.absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"The archive path already exists. Choose a new one: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".step-by-step-package-", dir=destination.parent) as scratch:
        pending = Path(scratch) / "bundle.zip"
        with ZipFile(pending, mode="x") as archive:
            for relative in sorted(files.keys() | {manifest_name}):
                if relative == manifest_name:
                    data = manifest_bytes
                else:
                    record = files[relative]
                    if not isinstance(record, dict) or not {"bytes", "sha256"} <= record.keys():
                        raise ValueError(f"Bundle manifest entry is incomplete: {relative}")
                    data = _asset_path(bundle, relative).read_bytes()
                    digest = hashlib.sha256(data).hexdigest()
                    if record["bytes"] != len(data) or record["sha256"] != digest:
                        raise ValueError(f"Bundle checksum mismatch: {relative}")
                _write_entry(archive, relative, data)
        with ZipFile(pending) as archive:
            if invalid := archive.testzip():
                raise ValueError(f"ZIP verification failed for {invalid}")
        try:
            os.link(pending, destination)
        except OSError as error:
            # Some filesystems have no hard links; a rename is still atomic within one directory.
            if error.errno not in (errno.EPERM, errno.ENOTSUP, errno.EXDEV, errno.EMLINK):
                raise
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(
                    f"The archive path appeared while packaging: {destination}"
                ) from error
            pending.rename(destination)
    return len(files) + 1
