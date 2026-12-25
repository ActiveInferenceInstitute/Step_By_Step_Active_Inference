"""Validate, run, and render the tutorial from a source checkout."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np

from ._root import repository_root, source_checkout
from .appendix import DYNAMIC, STATIC, run_appendix
from .curriculum import MANUSCRIPT_SOURCE, load_curriculum
from .gnn_models import MODELS, load_model
from .model_exports import export_model
from .package import write_verified_zip
from .reference import COMPANION_REVISION, bundle_spm_evidence, figure17_inputs
from .supplement import SUPPLEMENT
from .tables import table_rows

ROOT = repository_root()
FIGURES = tuple(f"{i:02}" for i in range(1, 18)) + ("a1",)
TABLES = ("01", "02", "03", "a1", "a2", "a3")
LOG = logging.getLogger(__name__)


def _read(name):
    return json.loads((ROOT / "catalog" / f"{name}.json").read_text(encoding="utf-8"))


def _definitions():
    from .simulations import SCENARIOS

    scenarios, coverage = _read("scenarios"), _read("coverage")
    expected_scenarios = (
        set(SCENARIOS)
        | STATIC.keys()
        | DYNAMIC.keys()
        | SUPPLEMENT.keys()
        | {"fitting", "figure17"}
    )
    if set(scenarios) != expected_scenarios:
        raise ValueError(
            f"Scenario catalog differs from dispatch: {sorted(set(scenarios) ^ expected_scenarios)}"
        )
    expected = (
        {f"figure-{number}" for number in FIGURES}
        | {f"table-{number}" for number in TABLES}
        | {f"equation-{i}" for i in range(1, 41)}
        | {f"equation-A.{i}" for i in range(1, 21)}
        | {f"equation-L{i}" for i in range(1, 7)}
        | STATIC.keys()
        | DYNAMIC.keys()
    )
    identifiers = [entry["id"] for entry in coverage]
    # Companion-script entries are open-ended; every other kind must be a known paper item.
    papers = {entry["id"] for entry in coverage if entry["kind"] != "supplement"}
    missing, extra = expected - set(identifiers), papers - expected
    if missing or extra or len(identifiers) != len(set(identifiers)):
        raise ValueError(
            f"Invalid coverage catalog. Missing: {sorted(missing)}. Unexpected: {sorted(extra)}"
        )
    for entry in coverage:
        if unknown := set(entry["scenarios"]) - scenarios.keys():
            raise ValueError(f"{entry['id']} refers to unknown scenarios: {sorted(unknown)}")
        if entry["kind"] == "figure" and not entry["panels"]:
            raise ValueError(f"{entry['id']} has no panel descriptions")
    return scenarios, coverage


def _json_value(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, default=_json_numpy)


def _json_numpy(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_json_value(value) + "\n", encoding="utf-8")


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(_json_value(row) + "\n")


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: _json_value(value)
                    if isinstance(value, (list, dict, np.ndarray))
                    else value
                    for key, value in row.items()
                }
            )


LICENSES = ("LICENSE", "LICENSE-CONTENT")  # code, then course content; both travel in the bundle


def _hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


_SOURCE_TOP_LEVEL = (
    "pyproject.toml",
    "uv.lock",
    ".python-version",
    "README.md",
    "CITATION.cff",
    ".gitignore",
    "AGENTS.md",
    *LICENSES,
)
_SOURCE_TREES = (
    "catalog",
    "docs",
    "models",
    "scripts",
    "src",
    "tests",
    ".github",
    "skills",
    ".aii",
)


def _tracked_files():
    """List the checkout's Git-tracked files, or None when Git is unavailable."""
    try:
        result = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
    except OSError, subprocess.SubprocessError:
        return None
    return [
        ROOT / name for name in result.stdout.split("\0") if name and (ROOT / name).is_file()
    ]


def _checkout_roots():
    files = [ROOT / name for name in _SOURCE_TOP_LEVEL if (ROOT / name).is_file()]
    for folder in _SOURCE_TREES:
        directory = ROOT / folder
        if directory.is_dir():
            files.extend(
                path
                for path in directory.rglob("*")
                if path.is_file() and "__pycache__" not in path.parts and path.name != ".DS_Store"
            )
    return files


def _source_files():
    """Bind the source tree, or the packaged data tree when running from a wheel."""
    if source_checkout():
        files = _tracked_files()
        if files is None:
            files = _checkout_roots()
    else:
        files = [
            path
            for path in ROOT.rglob("*")
            if path.is_file() and "__pycache__" not in path.parts and path.name != ".DS_Store"
        ]
    return {path.relative_to(ROOT).as_posix(): _hash(path) for path in sorted(files)}


def _revision():
    if not source_checkout():
        return None
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return result.stdout.strip()
    except OSError, subprocess.SubprocessError:
        return None


def _source_clean(output=None):
    """Report whether the checkout equals the recorded revision, or None without Git.

    A bundle staged inside the checkout is the result being described, so its own
    scratch directory does not count as an uncommitted change.
    """
    if not source_checkout():
        return None
    command = ["git", "status", "--porcelain", "--untracked-files=all"]
    if output is not None:
        scratch = output.resolve().parent
        if scratch.is_relative_to(ROOT) and scratch != ROOT:
            command += ["--", ".", f":(exclude){scratch.relative_to(ROOT).as_posix()}"]
    try:
        result = subprocess.run(
            command,
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        return not result.stdout.strip()
    except OSError, subprocess.SubprocessError:
        return None


def _random_source(result):
    """Separate archived reference draws from fresh seeded draws and from calculations."""
    if result.get("random_stream") == "reference-uniforms":
        return "archived-reference-draws"
    if "random_stream" in result:
        return "seeded-generator"
    return None


@contextmanager
def _output_directory(destination):
    """Leave any existing bundle intact and publish only a complete new directory."""
    destination = destination.absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(
            f"The output path already exists. Choose a new directory: {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as scratch:
        pending = Path(scratch) / "bundle"
        pending.mkdir()
        yield pending
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Output appeared while building: {destination}")
        pending.rename(destination)


def _compile_model(model_name, output, *, model_path=None):
    relative = f"compiled-models/{model_name}.json"
    destination = output / relative
    if not destination.is_file():
        entry = export_model(model_name, model_path)
        source = ROOT / entry["source"] if model_path is None else model_path
        _write_json(destination, {**entry, "source_sha256": _hash(source)})
    return relative


def _strict_errors(model):
    """Return what `gnn validate --strict` reports for one model file."""
    from gnn.cli.commands import run_validation_checks

    outcome = run_validation_checks(model.read_text(encoding="utf-8"), str(model))
    return [str(error) for error in outcome.errors]


def _check_edited_model(model, expected):
    """Apply the `gnn validate --strict` checks, so a run cannot skip a declared-shape error."""
    errors = _strict_errors(model)
    if errors:
        raise ValueError(
            f"{model} fails strict GNN validation: {'; '.join(errors)}. "
            f"Start again from a copy of models/{expected}.md."
        )
    try:
        # Read the file as it is now, bypassing the cache, so the message names the learner's file.
        load_model.__wrapped__(expected, model)
    except ValueError as error:
        raise ValueError(f"{error}. Compare it with models/{expected}.md.") from error


def _scenario_result(scenario, seed, output, override, model_role, bma_mode):
    """Run one scenario through its dispatcher and write the data files only that scenario has."""
    from .fitting import ACTION_CODES, CSV_FIELDS, OUTCOME_CODES, run_fitting
    from .simulations import run_scenario

    if scenario == "figure17":
        from .figure17 import run_figure17

        result = run_figure17(seed, inputs=figure17_inputs(seed), bma_mode=bma_mode)
        _write_json(
            output / "data" / "figure17-run.json",
            {
                key: value
                for key, value in result.items()
                if key not in {"demonstration", "trace", "summary"}
            },
        )
    elif scenario == "fitting":
        result = run_fitting(seed)
        action_labels = {code: label for label, code in ACTION_CODES.items()}
        outcome_labels = {
            action: {code: label for label, code in outcomes.items()}
            for action, outcomes in OUTCOME_CODES.items()
        }
        observations = []
        for row in result["trace"]:
            if row["kind"] == "prediction" and row["model"] == 2:
                action = action_labels[row["action"]]
                item = {field: row[field] for field in CSV_FIELDS[:3]}
                observations.append(
                    {**item, "action": action, "outcome": outcome_labels[action][row["outcome"]]}
                )
        _write_csv(output / "data" / "synthetic-behavior.csv", observations)
    elif scenario in SUPPLEMENT:
        result = SUPPLEMENT[scenario]()
    elif scenario in STATIC or scenario in DYNAMIC:
        result = run_appendix(scenario)
    else:
        result = run_scenario(scenario, seed, model_path=override, model_role=model_role)
    return result


def _projection_rows(trials):
    """Flatten each auditory trial's firing rates and projections to one row per sample."""
    rows = []
    for number, trial in enumerate(trials, 1):
        sample_per_epoch = len(trial["lower_firing"]) // len(trial["trace"])
        for sample, (low, high, lower, upper) in enumerate(
            zip(
                trial["lower_firing"],
                trial["upper_firing"],
                trial["lower_erp"],
                trial["upper_erp"],
                strict=True,
            )
        ):
            rows.append(
                {
                    "trial": number,
                    "sample": sample,
                    "epoch": sample // sample_per_epoch + 1,
                    "lower_firing": low,
                    "upper_firing": high,
                    "lower_projection_by_state": lower,
                    "upper_projection_by_state": upper,
                    "lower_summed_projection": float(np.sum(lower)),
                    "upper_summed_projection": float(np.sum(upper)),
                }
            )
    return rows


def _run(
    scenario,
    definition,
    seed,
    output,
    *,
    model=None,
    model_role=None,
    copy_models=False,
    bma_mode="stable",
):
    from .simulations import override_source

    override = None
    if model is not None:
        if model.suffix != ".md":
            raise ValueError("Use a native Markdown GNN file for --model")
        expected = override_source(scenario, model_role)
        _check_edited_model(model, expected)
        override = output / "models" / f"{expected}.md"
        override.parent.mkdir(exist_ok=True)
        shutil.copyfile(model, override)
    result = _scenario_result(scenario, seed, output, override, model_role, bma_mode)
    if not result["trace"] or not result["summary"]:
        raise ValueError(f"Scenario {scenario} produced no trace or summary")
    sources = result.get(
        "gnn_source", ["models/explore_exploit.md"] if scenario == "fitting" else []
    )
    if any(
        Path(source).parent != Path("models") or Path(source).suffix != ".md" for source in sources
    ):
        raise ValueError(f"{scenario} must declare native Markdown GNN model sources")
    model_hashes, native_models = {}, []
    for relative in sources:
        used_path = override if output / relative == override else ROOT / relative
        if copy_models:
            snapshot = output / relative
            snapshot.parent.mkdir(exist_ok=True)
            if not snapshot.exists():
                shutil.copyfile(used_path, snapshot)
        model_hashes[relative] = _hash(used_path)
        native_models.append(
            _compile_model(
                Path(relative).stem, output, model_path=override if used_path == override else None
            )
        )
    _write_jsonl(output / "traces" / f"{scenario}.jsonl", result["trace"])
    _write_csv(output / "summaries" / f"{scenario}.csv", result["summary"])
    projection_path = None
    if "report_controls" in result:
        projection_path = f"auditory-projections/{scenario}.csv"
        _write_csv(output / projection_path, _projection_rows(result["trials"]))
    if scenario == "figure17":
        random_source = "archived-reference-draws"
    elif scenario == "fitting":
        random_source = "seeded-generator"
    else:
        random_source = _random_source(result) or "none"
    initial = result.get("initial_inference", [])
    if initial:
        _write_jsonl(output / "initial-inference" / f"{scenario}.jsonl", initial)
    _write_json(
        output / "scenarios" / f"{scenario}.json",
        {
            **definition,
            "scenario": scenario,
            "seed": seed,
            "models": model_hashes,
            "compiled_models": native_models,
            **({"model_override": override.relative_to(output).as_posix()} if override else {}),
            **{
                key: result[key]
                for key in (
                    "inference_mode",
                    "axis_order",
                    "random_stream",
                    "random_draws_used",
                    "random_draws_consumed",
                )
                if key in result
            },
            **({"initial_inference": f"initial-inference/{scenario}.jsonl"} if initial else {}),
            **({"auditory_projection": projection_path} if projection_path else {}),
            **(
                {
                    "bma_mode": result["group"]["averaged"]["mode"],
                    "bma_evidence_source": result["group"]["averaged"]["evidence_source"],
                }
                if scenario == "figure17"
                else {}
            ),
            "random_source": random_source,
            "trace_records": len(result["trace"]),
            "summary_records": len(result["summary"]),
        },
    )
    return {**result, "random_source": random_source}


def _stable_svg_clip_ids(path):
    """Name clips by document order instead of raw floating-point bounds."""
    svg = path.read_text(encoding="utf-8")
    clip_ids = re.findall(r'<clipPath id="([^"]+)"', svg)
    replacements = {identifier: f"tutorial-clip-{i}" for i, identifier in enumerate(clip_ids, 1)}

    def replace(match):
        prefix, identifier = match.groups()
        return prefix + replacements.get(identifier, identifier)

    result = re.sub(r'(<clipPath id="|url\(#)([^"\)]+)', replace, svg)
    path.write_text(result, encoding="utf-8")


def _save_figures(output, results):
    from . import plots_concepts, plots_overview, plots_simulation
    from .plots_recovery import render_figure17

    target = output / "figures"
    target.mkdir()
    with matplotlib.rc_context({"svg.hashsalt": "step-by-step-gnn", "svg.fonttype": "path"}):
        for identifier in ("graphical-abstract", *FIGURES, *plots_overview.CHAPTER_ABSTRACTS):
            if identifier == "graphical-abstract":
                figure = plots_overview.render(results)
            elif identifier.startswith("abstract-"):
                figure = plots_overview.render_chapter(
                    identifier.removeprefix("abstract-"), results
                )
            elif identifier == "a1" or int(identifier) <= 7:
                figure = plots_concepts.render(
                    identifier if identifier == "a1" else int(identifier), results
                )
            elif identifier == "17":
                figure = render_figure17(results["figure17"])
            else:
                figure = plots_simulation.render(int(identifier), results)
            stem = identifier if "abstract" in identifier else f"figure-{identifier}"
            figure.savefig(
                target / f"{stem}.png",
                dpi=220,
                bbox_inches="tight",
                metadata={"Software": "Step by Step GNN"},
            )
            vector = target / f"{stem}.svg"
            figure.savefig(
                vector, bbox_inches="tight", metadata={"Date": None, "Creator": "Step by Step GNN"}
            )
            _stable_svg_clip_ids(vector)
            figure.clear()


def _manifest(output, *, rendered):
    manifest = output / "artifacts.json"
    artifacts = {
        path.relative_to(output).as_posix(): {"sha256": _hash(path), "bytes": path.stat().st_size}
        for path in sorted(output.rglob("*"))
        if path.is_file() and path != manifest
    }
    _write_json(
        manifest,
        {
            "schema": 1,
            "version": importlib.metadata.version("step-by-step-gnn"),
            "revision": _revision(),
            "source_clean": _source_clean(output),
            "runtime": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                **{
                    name: importlib.metadata.version(name)
                    for name in ("generalized-notation-notation", "numpy", "scipy", "matplotlib")
                },
            },
            "paper_doi": "10.1016/j.jmp.2021.102632",
            "paper_script_revision": COMPANION_REVISION,
            "reference_run": "Pinned SPM scripts executed in GNU Octave, scoped by spm-parity.json"
            if (output / "spm-parity.json").is_file()
            else None,
            "rendered": rendered,
            "source_sha256": _source_files(),
            "files": artifacts,
        },
    )


def _coverage_chapter(identifier, kind, figures):
    label = identifier.split("-", 1)[1]
    if kind == "figure":
        return figures[int(label) if label.isdigit() else label]
    if kind == "equation":
        return (
            "82_equation_crosswalk.md" if label.isdigit() else "83_appendix_equation_crosswalk.md"
        )
    if kind == "exercise":
        return "80_worked_exercises.md"
    if identifier == "table-01":
        return "20_explore_exploit_model.md"
    if identifier == "table-02":
        return "82_equation_crosswalk.md"
    return "70_formal_reference.md"


def _check_renderer():
    """Fail before the scientific build when the manuscript could not be rendered after it."""
    configured = os.environ.get("TEMPLATE_ROOT")
    if not configured or not Path(configured).is_absolute() or not Path(configured).is_dir():
        raise ValueError(
            "Set TEMPLATE_ROOT to the absolute path of the prepared docxology/template "
            "checkout, or add --scientific-only to skip the manuscript."
        )
    missing = [tool for tool in ("pandoc", "pandoc-crossref", "xelatex") if not shutil.which(tool)]
    if missing:
        raise ValueError(
            f"Rendering needs {', '.join(missing)} on PATH. Install the rendering tools, "
            "or add --scientific-only to skip the manuscript."
        )


def _build(
    output, scenarios, coverage, lessons, *, scientific_only, spm_witnesses=None, bma_mode="stable"
):
    if not scientific_only:
        _check_renderer()
    bundle_spm_evidence(output, spm_witnesses)
    results = {}
    for source in sorted(MODELS.glob("*.md")):
        _compile_model(source.stem, output)
    for scenario, definition in scenarios.items():
        LOG.info("Running %s", scenario)
        results[scenario] = _run(
            scenario, definition, definition["seed"], output, bma_mode=bma_mode
        )
    _save_figures(output, results)
    for table in TABLES:
        _write_csv(output / "tables" / f"table-{table}.csv", table_rows(table))
    figure_chapters = {
        **dict.fromkeys((1, 2, 3), "10_beliefs_and_free_energy.md"),
        **dict.fromkeys((4, 5, 6, 7), "20_explore_exploit_model.md"),
        **dict.fromkeys((8, 9), "30_policy_inference.md"),
        **dict.fromkeys((10, 11), "40_learning_and_neural_readouts.md"),
        12: "45_neural_process_theory.md",
        **dict.fromkeys((13, 14, 15, 16), "50_hierarchical_perception.md"),
        17: "60_fit_behavior.md",
        "a1": "70_formal_reference.md",
    }
    checked = []
    for entry in coverage:
        traces = [f"traces/{scenario}.jsonl" for scenario in entry["scenarios"]]
        artifacts = [*entry["artifacts"], *traces]
        for relative in artifacts:
            if not (output / relative).is_file():
                raise FileNotFoundError(f"{entry['id']} has no built artifact at {relative}")
        chapter = _coverage_chapter(entry["id"], entry["kind"], figure_chapters)
        if not (ROOT / MANUSCRIPT_SOURCE / chapter).is_file():
            raise FileNotFoundError(f"Missing manuscript source for {entry['id']}: {chapter}")
        checked.append(
            {
                **entry,
                "trace_files": traces,
                "random_sources": {
                    scenario: results[scenario]["random_source"] for scenario in entry["scenarios"]
                },
                "source_locator": f"https://doi.org/10.1016/j.jmp.2021.102632 (PDF page {entry['page']})",
                "companion_source_revision": COMPANION_REVISION,
                "manuscript_source": f"manuscript/{chapter}",
                "commands": [
                    f"uv run --locked step-by-step run --scenario {scenario}"
                    + (
                        " --bma-mode literal"
                        if scenario == "figure17" and bma_mode == "literal"
                        else ""
                    )
                    for scenario in entry["scenarios"]
                ],
            }
        )
    _write_json(output / "coverage.json", checked)
    _write_json(output / "lessons.json", lessons)
    for name in LICENSES:
        shutil.copyfile(ROOT / name, output / name)
    shutil.copytree(MODELS, output / "models", ignore=shutil.ignore_patterns(".DS_Store"))
    shutil.copytree(
        ROOT / MANUSCRIPT_SOURCE,
        output / "manuscript",
        ignore=shutil.ignore_patterns(".DS_Store", "README.md"),
    )
    _manifest(output, rendered=False)
    if not scientific_only:
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "render_manuscript.py"),
                "--bundle",
                str(output),
            ],
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            check=True,
            timeout=3600,
        )
        for relative in ("pdf/step-by-step-active-inference.pdf", "web/index.html", "render.json"):
            if not (output / relative).is_file():
                raise FileNotFoundError(f"The renderer omitted {relative}")
        _manifest(output, rendered=True)


def _parser():
    parser = argparse.ArgumentParser(prog="step-by-step", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("validate", help="check GNN extraction and paper coverage")
    subparsers.add_parser("list", help="list scenario identifiers")
    single = subparsers.add_parser("run", help="write one scenario trace and summary")
    single.add_argument(
        "--scenario", required=True, help="scenario identifier from `step-by-step list`"
    )
    single.add_argument(
        "--seed",
        type=int,
        help="non-negative random seed (default: the cataloged seed; analytic scenarios ignore it)",
    )
    single.add_argument(
        "--output", type=Path, help="new directory for the run (default: output/<scenario>)"
    )
    single.add_argument(
        "--bma-mode",
        choices=("stable", "literal"),
        help="choose Figure 17 model averaging (default: stable)",
    )
    single.add_argument(
        "--model", type=Path, help="run a supported scenario with a copy of its edited native GNN"
    )
    single.add_argument(
        "--model-role", choices=("upper", "lower"), help="choose which auditory level to replace"
    )
    lesson = subparsers.add_parser("lesson", help="list learning modules or run a selected module")
    lesson.add_argument("module", nargs="?", help="lesson identifier")
    lesson.add_argument(
        "--output", type=Path, help="write the lesson's scenario outputs into a new directory"
    )
    full = subparsers.add_parser(
        "build", help="build the complete companion bundle from a source checkout"
    )
    full.add_argument("--output", type=Path, required=True, help="new directory for the bundle")
    full.add_argument("--scientific-only", action="store_true", help="skip manuscript rendering")
    full.add_argument(
        "--bma-mode",
        choices=("stable", "literal"),
        default="stable",
        help="choose Figure 17 model averaging (default: stable)",
    )
    full.add_argument(
        "--spm-witnesses",
        type=Path,
        help="include the exact archived MATLAB-format reference outputs",
    )
    package = subparsers.add_parser("package", help="verify and zip a rendered bundle")
    package.add_argument(
        "--bundle", type=Path, required=True, help="fully rendered build directory"
    )
    package.add_argument("--output", type=Path, required=True, help="new ZIP archive path")
    compare = subparsers.add_parser(
        "compare", help="show what an edited run or a second fit changed relative to its baseline"
    )
    compare.add_argument("baseline", type=Path, help="run or fit directory to compare against")
    compare.add_argument(
        "edited", type=Path, help="run directory of the edited model, or the second fit"
    )
    compare.add_argument("--scenario", help="compare one scenario when the runs share several")
    compare.add_argument(
        "--field",
        action="append",
        default=[],
        help="print both values of this trace field where they differ (repeatable)",
    )
    compare.add_argument("--all", action="store_true", help="list every change")
    fit = subparsers.add_parser("fit", help="fit each participant in a behavioral CSV")
    fit.add_argument(
        "--data",
        type=Path,
        required=True,
        help="CSV with the header participant,trial,decision,action,outcome",
    )
    fit.add_argument(
        "--estimate-eta",
        action="store_true",
        help="also estimate the learning rate (default: hold it at its prior value)",
    )
    fit.add_argument(
        "--inference-mode",
        choices=("reduced-exact-context", "spm-publication"),
        default="reduced-exact-context",
        help="choose the likelihood replay solver",
    )
    fit.add_argument(
        "--optimizer",
        choices=("map-laplace", "spm-newton"),
        default="map-laplace",
        help="choose the variational fitting method",
    )
    fit.add_argument(
        "--strict",
        action="store_true",
        help="exit with status 1 if any participant's fit stops before converging",
    )
    fit.add_argument("--output", type=Path, required=True, help="new directory for fits.json")
    return parser


def _cmd_package(options):
    entries = write_verified_zip(options.bundle, options.output)
    print(f"Verified {entries} ZIP entries in {options.output.absolute()}")
    return 0


def _cmd_compare(options):
    from .compare import compare_runs

    print(
        "\n".join(
            compare_runs(
                options.baseline,
                options.edited,
                scenario=options.scenario,
                fields=options.field,
                limit=None if options.all else 12,
            )
        )
    )
    return 0


def _cmd_list(options):
    from .simulations import MODEL_OVERRIDES, SCENARIOS

    scenarios, _ = _definitions()
    for identifier, definition in scenarios.items():
        edited = identifier in MODEL_OVERRIDES or (
            identifier.startswith("auditory-") and identifier in SCENARIOS
        )
        print(f"{identifier:25} {definition['title']}{' [--model]' if edited else ''}")
    print("Scenarios marked [--model] accept an edited copy of their native GNN model.")
    return 0


def _cmd_validate(options, models=None):
    scenarios, coverage = _definitions()
    lessons = load_curriculum(ROOT, scenarios)
    paths = sorted((MODELS if models is None else models).glob("*.md"))
    if not paths:
        raise ValueError(f"Found no GNN models in {MODELS}")
    for path in paths:
        errors = _strict_errors(path)
        if errors:
            raise ValueError(f"{path.name} fails strict GNN validation: {'; '.join(errors)}")
        export_model(path.stem, None if models is None else path)
    print(
        f"Strictly validated and extracted {len(paths)} native GNN models. "
        f"Checked {len(coverage)} paper entries across {len(lessons)} learning modules."
    )
    return 0


def _cmd_run(options):
    scenarios, _ = _definitions()
    if options.scenario not in scenarios:
        raise ValueError(f"Unknown scenario {options.scenario!r}. Run `step-by-step list`.")
    if options.bma_mode is not None and options.scenario != "figure17":
        raise ValueError("--bma-mode is available for Figure 17")
    definition = scenarios[options.scenario]
    seed = options.seed if options.seed is not None else definition["seed"]
    if seed < 0:
        raise ValueError("The seed must be non-negative")
    if options.model_role is not None and options.model is None:
        raise ValueError("--model-role requires --model")
    if options.scenario == "figure17":
        figure17_inputs(seed)  # refuse an unarchived seed before creating any directory
    destination = options.output or Path("output") / options.scenario
    with _output_directory(destination) as output:
        _run(
            options.scenario,
            definition,
            seed,
            output,
            model=options.model,
            model_role=options.model_role,
            copy_models=True,
            bma_mode=options.bma_mode or "stable",
        )
        _manifest(output, rendered=False)
    print(destination.absolute())
    return 0


def _cmd_lesson(options):
    scenarios, _ = _definitions()
    lessons = load_curriculum(ROOT, scenarios)
    if options.module is None:
        if options.output is not None:
            raise ValueError("Choose a lesson identifier before adding --output")
        for identifier, lesson in lessons.items():
            print(f"{identifier:19} {lesson['title']} ({lesson['source']})")
        return 0
    if options.module not in lessons:
        raise ValueError(f"Unknown lesson {options.module!r}. Run `step-by-step lesson`.")
    lesson = lessons[options.module]
    print(f"{lesson['title']} ({lesson['source']})")
    print(lesson["objective"])
    print(lesson["gnn"])
    print(f"Scenarios: {', '.join(lesson['scenarios'])}")
    if options.output is None:
        print(
            "Add --output DIRECTORY to run them. To test an edited model, use "
            "`step-by-step run --scenario ID --model FILE`."
        )
        return 0
    with _output_directory(options.output) as output:
        _write_json(output / "lesson.json", {"id": options.module, **lesson})
        for identifier in lesson["scenarios"]:
            definition = scenarios[identifier]
            _run(identifier, definition, definition["seed"], output, copy_models=True)
        _manifest(output, rendered=False)
    print("Start with the CSV files in summaries/, then open the matching traces/.")
    print(options.output.absolute())
    return 0


def _fit_participant(participant, trials, options, fitted):
    """Fit one participant and return the record `fits.json` keeps, with its convergence flag."""
    from .fitting import PARAMETERS, fit_behavior

    LOG.info("Fitting participant %s", participant)
    try:
        result = fit_behavior(
            trials,
            estimate_eta=options.estimate_eta,
            inference_mode=options.inference_mode,
            optimizer=options.optimizer,
        )
    except (ArithmeticError, ValueError) as error:
        raise ValueError(
            f"Participant {participant}: the fit failed ({error}). No fits were written."
        ) from error
    if not (
        np.isfinite(result.position).all()
        and np.isfinite(result.covariance).all()
        and np.isfinite([result.log_evidence, result.log_likelihood]).all()
    ):
        raise ValueError(
            f"Participant {participant}: the fit produced a value that is not finite. "
            "No fits were written."
        )
    if not result.converged:
        LOG.warning(
            "Participant %s: the optimizer stopped before converging. "
            "Treat these estimates as provisional.",
            participant,
        )
    if result.regularized:
        LOG.warning(
            "Participant %s: the posterior curvature was regularized, "
            "so the reported intervals are approximate.",
            participant,
        )
    history = json.dumps(trials, sort_keys=True, separators=(",", ":"))
    record = {
        **asdict(result),
        "history_sha256": hashlib.sha256(history.encode("utf-8")).hexdigest(),
        "estimates": result.estimates,
        "interval": result.interval,
        "fitted_parameters": fitted,
        "fixed_parameters": [name for name in PARAMETERS if name not in fitted],
    }
    return record, result.converged


def _cmd_fit(options):
    from .fitting import PARAMETERS, load_behavior_csv

    fitted = list(PARAMETERS if options.estimate_eta else PARAMETERS[:2])
    histories = load_behavior_csv(options.data)
    stalled = []
    with _output_directory(options.output) as output:
        fits = {}
        for participant, trials in histories.items():
            fits[participant], converged = _fit_participant(participant, trials, options, fitted)
            if not converged:
                stalled.append(participant)
        _write_json(output / "fits.json", fits)
    if options.strict and stalled:
        LOG.error(
            "--strict: %d fit(s) stopped before converging (%s). The results are in %s",
            len(stalled),
            ", ".join(stalled),
            options.output.absolute(),
        )
        return 1
    print(options.output.absolute())
    return 0


def _cmd_build(options):
    if not source_checkout():
        raise ValueError(
            "`step-by-step build` requires a source checkout: the installed wheel ships the "
            "catalogs, models and manuscript text for validate, list, lesson and run, but not "
            "the renderer, reproducibility notes or license files. Run the build from a clone."
        )
    scenarios, coverage = _definitions()
    with _output_directory(options.output) as output:
        _build(
            output,
            scenarios,
            coverage,
            load_curriculum(ROOT, scenarios),
            scientific_only=options.scientific_only,
            spm_witnesses=options.spm_witnesses,
            bma_mode=options.bma_mode,
        )
    print(options.output.absolute())
    return 0


COMMANDS = {
    "package": _cmd_package,
    "compare": _cmd_compare,
    "list": _cmd_list,
    "validate": _cmd_validate,
    "run": _cmd_run,
    "lesson": _cmd_lesson,
    "fit": _cmd_fit,
    "build": _cmd_build,
}


def main(argv=None):
    options = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    # The extractor reports routine shape inferences at INFO, which read like problems.
    logging.getLogger("gnn").setLevel(logging.WARNING)
    matplotlib.use("Agg")
    os.environ.setdefault("SOURCE_DATE_EPOCH", "1643932800")
    try:
        return COMMANDS[options.command](options)
    except (
        OSError,
        RuntimeError,
        ValueError,
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
    ) as error:
        LOG.error("%s", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
