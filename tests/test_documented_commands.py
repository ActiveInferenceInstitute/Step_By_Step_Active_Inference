"""Every command the course prints must be one the command line accepts."""

import json
import re
import shlex
import tomllib
from pathlib import Path

import pytest

from step_by_step.cli import _parser, main

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "README.md",
    "docs/development/contributing.md",
    "docs/manuscript/87_software_reproducibility.md",
)
GNN_NOTATION_DOI = "10.5281/zenodo.7803328"


def _publication():
    config = (ROOT / "docs/manuscript/config.yaml").read_text(encoding="utf-8")
    block = re.search(r"^publication:\n((?:  .*\n)+)", config, re.MULTILINE).group(1)
    return dict(re.findall(r'^  (\w+): "([^"]*)"$', block, re.MULTILINE))


def _commands():
    for name in SOURCES:
        text = (ROOT / name).read_text(encoding="utf-8")
        for block in re.findall(r"```sh\n(.*?)```", text, flags=re.DOTALL):
            for line in block.replace("\\\n", " ").splitlines():
                words = shlex.split(line)
                if "step-by-step" in words:
                    yield name, words[words.index("step-by-step") + 1 :]


COMMANDS = list(_commands())


def test_the_documents_print_commands_to_check():
    assert {name for name, _ in COMMANDS} == set(SOURCES)
    assert {words[0] for _, words in COMMANDS} >= {"run", "lesson", "compare", "fit", "build"}


@pytest.mark.parametrize(("name", "words"), COMMANDS, ids=lambda value: " ".join(value)[:60])
def test_documented_command_parses_and_names_known_scenarios(name, words):
    try:
        options = _parser().parse_args(words)
    except SystemExit:
        pytest.fail(f"{name} prints a command the parser rejects: step-by-step {' '.join(words)}")
    scenarios = json.loads((ROOT / "catalog/scenarios.json").read_text(encoding="utf-8"))
    lessons = json.loads((ROOT / "catalog/lessons.json").read_text(encoding="utf-8"))
    if options.command in ("run", "compare") and options.scenario is not None:
        assert options.scenario in scenarios
    if options.command == "lesson" and options.module is not None:
        assert options.module in lessons


def test_every_version_site_agrees():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked = next(entry for entry in lock["package"] if entry["name"] == project["name"])
    sites = {
        "uv.lock": locked["version"],
        "docs/manuscript/config.yaml": re.search(
            r'^  version: "([^"]+)"$',
            (ROOT / "docs/manuscript/config.yaml").read_text(),
            re.MULTILINE,
        ).group(1),
        "CITATION.cff": re.search(
            r'^version: "([^"]+)"$', (ROOT / "CITATION.cff").read_text(), re.MULTILINE
        ).group(1),
    }
    assert sites == dict.fromkeys(sites, project["version"])


def test_every_doi_site_names_the_same_record():
    publication = _publication()
    doi = publication["doi"]
    assert re.fullmatch(r"10\.5281/zenodo\.\d+", doi)
    assert "doi_status" not in publication
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert re.findall(r'^doi: "([^"]+)"$', citation, re.MULTILINE) == [doi]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert set(re.findall(r"10\.5281/zenodo\.\d+", readme)) == {doi, GNN_NOTATION_DOI}
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert f"Version {version['version']} is [doi:{doi}]" in readme


def test_every_repository_link_names_the_published_repository():
    repository = _publication()["repository"]
    assert re.fullmatch(r"https://github\.com/ActiveInferenceInstitute/\w+", repository)
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert re.findall(r'^repository-code: "([^"]+)"$', citation, re.MULTILINE) == [repository]
    pattern = r"https://github\.com/ActiveInferenceInstitute/(?!Generalized_Notation_Notation)\w+"
    for name in (
        "README.md",
        "docs/reproducibility/numerical-parity.md",
        "docs/manuscript/87_software_reproducibility.md",
    ):
        found = set(re.findall(pattern, (ROOT / name).read_text(encoding="utf-8")))
        assert found == {repository}, name
    guide = (ROOT / "docs/manuscript/00_reading_guide.md").read_text(encoding="utf-8")
    assert f"[{repository.removeprefix('https://')}]({{{{REPOSITORY_URL}}}})" in guide


def test_every_gnn_citation_names_the_locked_revision():
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked = next(e for e in lock["package"] if e["name"] == "generalized-notation-notation")
    revision = locked["source"]["git"].rsplit("#", 1)[1]
    source = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["uv"]
    assert source["sources"]["generalized-notation-notation"]["rev"] == revision
    tree = "Generalized_Notation_Notation/tree/"
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    references = (ROOT / "docs/manuscript/references.bib").read_text(encoding="utf-8")
    assert re.findall(rf"{tree}([0-9a-f]+)", readme) == [revision]
    assert re.findall(rf"{tree}([0-9a-f]+)", references) == [revision]
    assert f"software, v{locked['version']}]" in readme
    assert f"Software, version {locked['version']}}}" in references


def test_the_readme_shows_the_line_validate_prints(capsys):
    assert main(["validate"]) == 0
    printed = capsys.readouterr().out.strip()
    assert f"```text\n{printed}\n```" in (ROOT / "README.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "baseline_command",
    [("lesson", "foundations"), ("run", "--scenario", "perception")],
    ids=["readme", "appendix-g"],
)
def test_shaded_disc_recovers_prior_from_documented_runs(baseline_command, tmp_path):
    source = ROOT / "models/perception.md"
    original = source.read_bytes()
    edited = tmp_path / "disc.md"
    edited.write_bytes(original.replace(b"ObservedOutcomes={(0)}", b"ObservedOutcomes={(1)}"))
    baseline, alternate = (str(tmp_path / name) for name in ("baseline", "alternate"))

    assert main([*baseline_command, "--output", baseline]) == 0
    assert (
        main(["run", "--scenario", "perception", "--model", str(edited), "--output", alternate])
        == 0
    )
    assert main(["compare", baseline, alternate]) == 0
    assert source.read_bytes() == original

    def trace(directory):
        records = (Path(directory) / "traces/perception.jsonl").read_text(encoding="utf-8")
        return {row["state"]: row for row in map(json.loads, records.splitlines())}

    first, second = trace(baseline), trace(alternate)
    for state, prior, joint in (
        ("concave", 0.45, (0.405, 0.045)),
        ("convex", 0.55, (0.055, 0.495)),
    ):
        left, right = first[state], second[state]
        evidence = (left["evidence"], right["evidence"])
        assert evidence == pytest.approx((0.46, 0.54), rel=0, abs=1e-14)
        assert (left["prior"], right["prior"]) == pytest.approx((prior, prior), rel=0, abs=1e-14)
        weighted = (evidence[0] * left["posterior"], evidence[1] * right["posterior"])
        assert weighted == pytest.approx(joint, rel=0, abs=1e-14)
        assert sum(weighted) == pytest.approx(prior, rel=0, abs=1e-14)
        unweighted = (left["posterior"] + right["posterior"]) / 2
        assert abs(unweighted - prior) > 0.03


def test_license_files_and_metadata_agree():
    from step_by_step.cli import LICENSES, _source_files

    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert tuple(project["license-files"]) == LICENSES
    assert project["license"] == "GPL-2.0-or-later"
    assert "GNU GENERAL PUBLIC LICENSE" in (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Version 2, June 1991" in (ROOT / "LICENSE").read_text(encoding="utf-8")
    content = (ROOT / "LICENSE-CONTENT").read_text(encoding="utf-8")
    assert content.splitlines()[0] == "Creative Commons Attribution 4.0 International"
    for identifier in ("GPL-2.0-or-later", "CC-BY-4.0"):
        assert f"  - {identifier}\n" in citation
        assert f"`{identifier}`" in readme
    assert set(LICENSES) <= set(_source_files())
    publication = _publication()
    assert publication["code_license"] == project["license"]
    assert publication["content_license"].replace(" ", "-") == "CC-BY-4.0"
    guide = (ROOT / "docs/manuscript/00_reading_guide.md").read_text(encoding="utf-8")
    title = content.splitlines()[0]
    assert f"[{title}](../LICENSE-CONTENT)" + " ({{CONTENT_LICENSE}})" in guide
    for token in ("{{CODE_LICENSE}}", "{{CITE_AS}}", "CC BY-NC-ND 4.0"):
        assert token in guide
    assert "{{LICENSE_LINE}}" in (ROOT / "docs/manuscript/preamble.md").read_text(encoding="utf-8")
