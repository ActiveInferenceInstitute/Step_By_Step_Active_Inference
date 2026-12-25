"""Bound the archived parity evidence without needing the private witness archive."""

import json
import re
from hashlib import sha256
from pathlib import Path

from step_by_step.reference import (
    COMPANION_REVISION,
    FIGURE17_INPUTS,
    FIGURE17_REPORT,
    REPORT,
    ROOT,
    SPM_REVISION,
    TAPES,
    bundle_spm_evidence,
)

SHA256 = re.compile(r"[0-9a-f]{64}")
SEEDS = {"20220204", "7"}


def _load(name):
    return json.loads((ROOT / "catalog" / name).read_text(encoding="utf-8"))


def _assert_reference(reference):
    assert reference["author_revision"] == COMPANION_REVISION
    assert reference["spm_revision"] == SPM_REVISION
    assert reference["seed"] == 20220204
    assert reference["engine"] == "GNU Octave"
    assert reference["runtime"] == "8.4.0"


def _assert_witnesses(hashes):
    assert hashes
    for name, digest in hashes.items():
        assert Path(name).name == name and name.endswith(".mat"), name
        assert SHA256.fullmatch(digest), (name, digest)


def test_archived_parity_reports_bind_their_reference_and_witnesses():
    parity = _load(REPORT)
    uniforms = _load(TAPES)
    assert parity["passed"] is True
    assert parity["reference"] == uniforms["reference"]
    _assert_reference(parity["reference"])
    _assert_witnesses(parity["witness_sha256"])
    assert uniforms["witness_sha256"]
    assert set(uniforms["witness_sha256"]) <= set(parity["witness_sha256"])
    for name, digest in uniforms["witness_sha256"].items():
        assert parity["witness_sha256"][name] == digest
    assert uniforms["scenarios"]


def test_figure17_report_matches_its_inputs_and_both_seeds():
    report = _load(FIGURE17_REPORT)
    inputs_path = ROOT / "catalog" / FIGURE17_INPUTS
    inputs = json.loads(inputs_path.read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["inputs_sha256"] == sha256(inputs_path.read_bytes()).hexdigest()
    assert set(inputs["seeds"]) == set(report["results_by_seed"]) == SEEDS
    _assert_witnesses(report["witness_sha256"])
    for seed in SEEDS:
        for suffix in ("demo", "cohorts", "group"):
            assert f"figure17-{seed}-{suffix}.mat" in report["witness_sha256"]
    assert report["sources"]


def test_bundle_evidence_copies_the_archived_reports_without_the_private_archive(tmp_path):
    output = tmp_path / "bundle"
    output.mkdir()
    reference = bundle_spm_evidence(output)
    _assert_reference(reference)
    for name in (REPORT, TAPES, FIGURE17_REPORT, FIGURE17_INPUTS, "numerical-parity.md"):
        assert (output / name).is_file(), name
