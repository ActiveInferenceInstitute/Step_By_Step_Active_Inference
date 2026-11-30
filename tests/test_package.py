"""Release packaging preserves only verified manuscript assets."""

import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import pytest

from step_by_step.package import write_verified_zip


def _bundle(root: Path) -> Path:
    root.mkdir()
    files = {
        "pdf/step-by-step-active-inference.pdf": b"PDF content",
        "render.json": b'{"pdf_pages": 1}',
        "web/index.html": b"<html>Rendered manuscript</html>",
    }
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
    (root / "artifacts.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "revision": "0" * 40,
                "source_clean": True,
                "rendered": True,
                "files": {
                    name: {"bytes": len(data), "sha256": sha256(data).hexdigest()}
                    for name, data in files.items()
                },
            }
        )
    )
    return root


def test_zip_has_exact_manifested_assets_and_matching_rebuild(tmp_path):
    bundle = _bundle(tmp_path / "bundle")
    (bundle / "unmanifested.txt").write_text("outside the reviewed package")
    first, second = tmp_path / "first.zip", tmp_path / "second.zip"
    assert write_verified_zip(bundle, first) == 4
    assert write_verified_zip(bundle, second) == 4
    assert first.read_bytes() == second.read_bytes()
    with ZipFile(first) as archive:
        assert archive.testzip() is None
        assert (
            archive.read("step-by-step-gnn/artifacts.json")
            == (bundle / "artifacts.json").read_bytes()
        )
        assert (
            archive.read("step-by-step-gnn/web/index.html")
            == (bundle / "web/index.html").read_bytes()
        )
        assert "step-by-step-gnn/unmanifested.txt" not in archive.namelist()
    with pytest.raises(FileExistsError):
        write_verified_zip(bundle, first)


def test_zip_rejects_different_asset_bytes_and_keeps_destination_absent(tmp_path):
    bundle = _bundle(tmp_path / "bundle")
    (bundle / "web/index.html").write_text("changed after validation")
    destination = tmp_path / "release.zip"
    with pytest.raises(ValueError, match="checksum mismatch"):
        write_verified_zip(bundle, destination)
    assert not destination.exists()


def test_zip_refuses_asset_outside_bundle(tmp_path):
    bundle = _bundle(tmp_path / "bundle")
    manifest_path = bundle / "artifacts.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["files"]["../outside.txt"] = {"bytes": 4, "sha256": sha256(b"data").hexdigest()}
    manifest_path.write_text(json.dumps(manifest))
    destination = tmp_path / "release.zip"
    with pytest.raises(ValueError, match="Invalid manifest path"):
        write_verified_zip(bundle, destination)
    assert not destination.exists()


def test_incomplete_manifest_record_is_reported_as_a_bundle_error(tmp_path):
    bundle = _bundle(tmp_path / "bundle")
    manifest = json.loads((bundle / "artifacts.json").read_text())
    del manifest["files"]["render.json"]["bytes"]
    (bundle / "artifacts.json").write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="incomplete: render.json"):
        write_verified_zip(bundle, tmp_path / "bundle.zip")
    assert not (tmp_path / "bundle.zip").exists()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"revision": None}, "built from a Git revision"),
        ({"source_clean": False}, "uncommitted or untracked files"),
        ({"source_clean": None}, "without a completed `git status` check"),
    ],
)
def test_package_refuses_a_bundle_not_bound_to_committed_sources(tmp_path, change, message):
    bundle = _bundle(tmp_path / "bundle")
    manifest = json.loads((bundle / "artifacts.json").read_text())
    (bundle / "artifacts.json").write_text(json.dumps({**manifest, **change}))

    with pytest.raises(ValueError, match=message):
        write_verified_zip(bundle, tmp_path / "bundle.zip")
    assert not (tmp_path / "bundle.zip").exists()


def test_unlisted_bundle_files_are_reported_and_left_out(tmp_path, caplog):
    bundle = _bundle(tmp_path / "bundle")
    (bundle / "stray.txt").write_text("not in the manifest")

    with caplog.at_level("WARNING"):
        write_verified_zip(bundle, tmp_path / "bundle.zip")

    assert "1 unlisted file(s)" in caplog.text
    assert "stray.txt" in caplog.text
    with ZipFile(tmp_path / "bundle.zip") as archive:
        assert "stray.txt" not in archive.namelist()


def test_package_explains_a_manifest_that_is_not_an_object(tmp_path):
    bundle = _bundle(tmp_path / "bundle")
    (bundle / "artifacts.json").write_text("[]")

    with pytest.raises(ValueError, match="must map paths to checksums"):
        write_verified_zip(bundle, tmp_path / "bundle.zip")


@pytest.mark.parametrize("member", ["schema", "render.json", "sha256"])
def test_package_rejects_duplicate_manifest_members(tmp_path, member):
    bundle = _bundle(tmp_path / "bundle")
    manifest_path = bundle / "artifacts.json"
    member_start = f"{json.dumps(member)}:"
    manifest_path.write_text(
        manifest_path.read_text().replace(member_start, f"{member_start} null, {member_start}", 1)
    )
    destination = tmp_path / "bundle.zip"

    with pytest.raises(ValueError, match="Duplicate build manifest member"):
        write_verified_zip(bundle, destination)
    assert not destination.exists()


@pytest.mark.parametrize("change", [{"schema": True}, {"schema": 1.0}, {"rendered": "false"}])
def test_package_requires_typed_manifest_qualification(tmp_path, change):
    bundle = _bundle(tmp_path / "bundle")
    manifest_path = bundle / "artifacts.json"
    manifest = json.loads(manifest_path.read_text())
    manifest_path.write_text(json.dumps({**manifest, **change}))
    destination = tmp_path / "bundle.zip"

    with pytest.raises(ValueError, match="requires a complete rendered manuscript bundle"):
        write_verified_zip(bundle, destination)
    assert not destination.exists()


def test_package_renames_into_place_where_hard_links_are_unavailable(tmp_path, monkeypatch):
    import errno
    import os

    def refuse(source, destination):
        raise OSError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(os, "link", refuse)
    bundle = _bundle(tmp_path / "bundle")

    assert write_verified_zip(bundle, tmp_path / "bundle.zip") == 4
    with ZipFile(tmp_path / "bundle.zip") as archive:
        assert archive.testzip() is None
