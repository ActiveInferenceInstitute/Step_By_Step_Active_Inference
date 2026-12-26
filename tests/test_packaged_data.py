import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

from step_by_step._root import repository_root

ROOT = Path(__file__).resolve().parents[1]


def _run(command, **options):
    return subprocess.run(command, check=True, text=True, capture_output=True, **options)


def _install_wheel(tmp_path):
    uv = shutil.which("uv")
    assert uv, "the wheel smoke test needs uv on PATH"
    wheel_dir = tmp_path / "dist"
    wheel_dir.mkdir()
    _run([uv, "build", "--wheel", "--out-dir", str(wheel_dir), str(ROOT)])
    (wheel,) = wheel_dir.glob("*.whl")

    venv = tmp_path / "venv"
    _run([sys.executable, "-m", "venv", "--without-pip", str(venv)])
    python = venv / "bin" / "python"
    (site_packages,) = venv.glob("lib/python*/site-packages")
    inherited = [
        path
        for path in sys.path
        if path and Path(path).is_dir() and "site-packages" in Path(path).parts
    ]
    (site_packages / "_inherited_dependencies.pth").write_text(
        "\n".join(inherited) + "\n", encoding="utf-8"
    )
    _run(
        [
            uv,
            "pip",
            "install",
            "--python",
            str(python),
            "--no-deps",
            "--offline",
            str(wheel),
        ]
    )
    return wheel, venv / "bin" / "step-by-step", site_packages


def test_built_wheel_runs_validate_list_lesson_and_run_outside_the_checkout(tmp_path):
    wheel, executable, site_packages = _install_wheel(tmp_path)
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
    assert "step_by_step/_data/catalog/scenarios.json" in names
    assert "step_by_step/_data/models/perception.md" in names
    assert "step_by_step/_data/docs/manuscript/README.md" in names

    outside = tmp_path / "outside"
    outside.mkdir()

    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)

    def cli(*arguments):
        return subprocess.run(
            [str(executable), *arguments],
            check=False,
            cwd=outside,
            capture_output=True,
            text=True,
            env=environment,
        )

    listed = cli("list")
    assert listed.returncode == 0, listed.stderr
    assert "perception" in listed.stdout

    validated = cli("validate")
    assert validated.returncode == 0, validated.stderr
    assert "Strictly validated and extracted 17 native GNN models." in validated.stdout

    run = cli("run", "--scenario", "perception", "--output", "run/perception")
    assert run.returncode == 0, run.stderr
    manifest = json.loads((outside / "run/perception/artifacts.json").read_text())
    assert manifest["revision"] is None
    assert manifest["source_sha256"]["catalog/scenarios.json"]
    assert manifest["source_sha256"]["models/perception.md"]
    assert "pyproject.toml" not in manifest["source_sha256"]
    installed = site_packages / "step_by_step" / "_data"
    for relative in manifest["source_sha256"]:
        assert (installed / relative).is_file(), relative
    assert "traces/perception.jsonl" in manifest["files"]
    assert "scenarios/perception.json" in manifest["files"]

    lesson = cli("lesson", "foundations", "--output", "lesson/foundations")
    assert lesson.returncode == 0, lesson.stderr
    lesson_manifest = json.loads((outside / "lesson/foundations/artifacts.json").read_text())
    assert "lesson.json" in lesson_manifest["files"]
    assert lesson_manifest["source_sha256"]["catalog/lessons.json"]

    build = cli("build", "--scientific-only", "--output", "build")
    assert build.returncode == 1
    assert "requires a source checkout" in build.stderr
    assert not (outside / "build").exists()


def test_source_checkout_root_holds_the_catalog_and_models():
    root = repository_root()
    assert (root / "catalog" / "scenarios.json").is_file()
    assert (root / "models").is_dir()


def test_installed_layout_resolves_the_packaged_data(tmp_path):
    package = tmp_path / "site" / "step_by_step"
    package.mkdir(parents=True)
    shutil.copyfile(ROOT / "src" / "step_by_step" / "_root.py", package / "_root.py")
    (package / "_data" / "catalog").mkdir(parents=True)
    (package / "_data" / "catalog" / "scenarios.json").write_text("{}", encoding="utf-8")
    (package / "_data" / "models").mkdir()

    spec = importlib.util.spec_from_file_location("installed_root", package / "_root.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.repository_root() == package / "_data"


def test_wheel_ships_every_forced_tree():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    forced = project["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
    for source in forced:
        path = ROOT / source
        assert path.is_dir(), source
