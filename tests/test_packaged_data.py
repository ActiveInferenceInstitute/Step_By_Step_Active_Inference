import importlib.util
import shutil
import tomllib
from pathlib import Path

from step_by_step._root import repository_root

ROOT = Path(__file__).resolve().parents[1]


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
