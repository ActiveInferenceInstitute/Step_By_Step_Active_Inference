"""The local CI script is the project's continuous-integration gate and hosted entry point."""

import re
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "local_ci.sh"


def test_local_ci_script_parses_and_explains_itself():
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)
    result = subprocess.run(
        ["bash", str(SCRIPT), "--help"], check=True, capture_output=True, text=True
    )
    assert "Usage: scripts/local_ci.sh" in result.stdout
    assert "--witnesses DIR" in result.stdout


def test_release_options_require_witnesses_and_a_renderer():
    result = subprocess.run(
        ["bash", str(SCRIPT), "--render"],
        check=False,
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin", "HOME": str(ROOT)},
    )
    assert result.returncode == 2
    assert "--render needs --witnesses" in result.stderr


def test_hosted_workflow_invokes_the_local_gate_and_dependabot_tracks_actions():
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())
    assert workflow["name"] == "ci"
    # PyYAML's YAML 1.1 resolver reads the unquoted `on` key as boolean True.
    triggers = workflow.get("on", workflow.get(True))
    assert isinstance(triggers, dict)
    assert set(triggers) >= {"push", "pull_request", "workflow_dispatch"}
    assert triggers["push"]["branches"] == ["main"]
    assert triggers["pull_request"]["branches"] == ["main"]
    assert workflow["permissions"] == {"contents": "read"}

    job = workflow["jobs"]["local-ci"]
    assert job["runs-on"] == "ubuntu-latest"
    steps = job["steps"]
    pinned = [step["uses"] for step in steps if "uses" in step]
    assert pinned
    for action in pinned:
        assert re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+@[0-9a-f]{40}", action), action

    checkout_index = next(
        index
        for index, step in enumerate(steps)
        if step.get("uses", "").startswith("actions/checkout@")
    )
    setup_index = next(
        index
        for index, step in enumerate(steps)
        if step.get("uses", "").startswith("actions/setup-python@")
    )
    assert steps[setup_index]["with"]["python-version"] == "3.14"
    gate_index = next(
        index
        for index, step in enumerate(steps)
        if step.get("run", "").strip() == "scripts/local_ci.sh"
    )
    assert checkout_index < setup_index < gate_index
    gate = steps[gate_index]
    assert gate["env"]["STEP_BY_STEP_CI_RECEIPTS"] == "${{ runner.temp }}/step-by-step-ci"
    assert any(
        step.get("run", "").strip().startswith("python -m pip install uv==")
        for step in steps[:gate_index]
    )

    dependabot = yaml.safe_load((ROOT / ".github" / "dependabot.yml").read_text())
    assert dependabot["version"] == 2
    actions = [
        update
        for update in dependabot["updates"]
        if update["package-ecosystem"] == "github-actions"
    ]
    assert actions
    assert actions[0]["directory"] == "/"
    assert actions[0]["schedule"]["interval"] == "weekly"


def test_an_option_without_its_directory_is_explained():
    result = subprocess.run(
        ["bash", str(SCRIPT), "--receipts"], check=False, capture_output=True, text=True
    )
    assert result.returncode == 2
    assert "--receipts needs a directory" in result.stderr


def test_script_avoids_expansions_that_abort_under_the_macos_system_shell():
    # bash 3.2 treats an empty array as unbound under `set -u`, so a guarded
    # expansion or a non-empty array is required wherever one is expanded.
    text = SCRIPT.read_text()
    empties = [line.split("=")[0].split()[-1] for line in text.splitlines() if "=()" in line]
    appended = {name for name in empties if f"{name}+=(" in text}
    assert not [name for name in empties if name not in appended]
