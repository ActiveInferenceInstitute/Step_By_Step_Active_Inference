"""The local CI script is the project's only continuous-integration gate."""

import subprocess
from pathlib import Path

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


def test_no_hosted_ci_configuration_is_checked_in():
    hosted = [".github/workflows", ".gitlab-ci.yml", ".circleci", "azure-pipelines.yml"]
    assert not [name for name in hosted if (ROOT / name).exists()]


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
