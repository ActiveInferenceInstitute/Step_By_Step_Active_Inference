"""Bind the published seed and bundles to archived SPM run evidence."""

import json
from functools import cache
from hashlib import file_digest
from pathlib import Path
from shutil import copyfile

from ._root import repository_root

ROOT = repository_root()
REPORT = "spm-parity.json"
TAPES = "spm-uniforms.json"
FIGURE17_REPORT = "spm-figure17.json"
FIGURE17_INPUTS = "spm-figure17-inputs.json"
# The publication-era companion scripts that every reference run and source model cites.
COMPANION_REVISION = "20a3c06456dec925a6b2f4bcdf3b1639ed5cfafb"
SPM_REVISION = "3085dac00ac804adb190a7e82c6ef11866c8af02"  # spm/spm12, release r7771


@cache
def _uniform_catalog():
    return json.loads((ROOT / "catalog" / TAPES).read_text(encoding="utf-8"))


def reference_uniforms(scenario, seed, *, count=None):
    catalog = _uniform_catalog()
    if seed == catalog["reference"]["seed"]:
        tape = catalog["scenarios"].get(scenario.removesuffix("-intended"))
        if tape is not None and (count is None or len(tape) == count):
            return tape
    return None


@cache
def _figure17_evidence():
    report = json.loads((ROOT / "catalog" / FIGURE17_REPORT).read_text(encoding="utf-8"))
    with (ROOT / "catalog" / FIGURE17_INPUTS).open("rb") as stream:
        actual = file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        inputs = json.load(stream)
    if (
        not report["passed"]
        or actual != report["inputs_sha256"]
        or set(inputs["seeds"]) != set(report["results_by_seed"])
    ):
        raise ValueError("Figure 17 inputs must match the passing comparison report")
    return report, inputs


def figure17_inputs(seed):
    _, inputs = _figure17_evidence()
    try:
        return inputs["seeds"][str(seed)]
    except KeyError as error:
        raise ValueError(
            f"Figure 17 requires one of the archived Octave seeds, {' or '.join(inputs['seeds'])}"
        ) from error


def bundle_spm_evidence(output, witnesses=None):
    report_path = ROOT / "catalog" / REPORT
    report = json.loads(report_path.read_text(encoding="utf-8"))
    uniforms = _uniform_catalog()
    if (
        not report.get("passed")
        or report["reference"] != uniforms["reference"]
        or any(
            report["witness_sha256"].get(name) != digest
            for name, digest in uniforms["witness_sha256"].items()
        )
    ):
        raise ValueError(
            "The bundled SPM report and uniform draws require matching passing evidence"
        )
    copyfile(report_path, output / REPORT)
    copyfile(ROOT / "catalog" / TAPES, output / TAPES)
    figure17, _ = _figure17_evidence()
    for asset in (FIGURE17_REPORT, FIGURE17_INPUTS):
        copyfile(ROOT / "catalog" / asset, output / asset)
    copyfile(
        ROOT / "docs" / "reproducibility" / "numerical-parity.md", output / "numerical-parity.md"
    )
    if witnesses is not None:
        destination = output / "spm-witnesses"
        destination.mkdir()
        for name, expected in {**report["witness_sha256"], **figure17["witness_sha256"]}.items():
            if Path(name).name != name or not name.endswith(".mat"):
                raise ValueError(f"Invalid SPM witness name {name!r}")
            target = destination / name
            copyfile(witnesses / name, target)
            with target.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"The {name} witness does not match the verified comparison")
    return report["reference"]
