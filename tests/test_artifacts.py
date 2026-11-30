import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from step_by_step.cli import _definitions, _output_directory, _stable_svg_clip_ids, main
from step_by_step.supplement import novelty, policy_costs, prediction_error


def test_catalog_covers_every_published_figure_and_table():
    _, entries = _definitions()
    assert sum(entry["kind"] == "figure" for entry in entries) == 18
    assert sum(entry["kind"] == "table" for entry in entries) == 6
    assert sum(entry["kind"] == "equation" for entry in entries) == 66
    assert sum(entry["kind"] == "exercise" for entry in entries) == 4


def test_output_is_only_published_on_success(tmp_path):
    destination = tmp_path / "bundle"
    with pytest.raises(ValueError, match="failure"), _output_directory(destination) as stage:
        (stage / "partial").write_text("incomplete")
        raise ValueError("failure")
    assert not list(tmp_path.iterdir())
    with _output_directory(destination) as stage:
        (stage / "done").write_text("complete")
    assert (destination / "done").read_text() == "complete"
    with pytest.raises(FileExistsError), _output_directory(destination):
        pytest.fail("An existing bundle must not be replaced")


def test_one_scenario_saves_line_records_and_model_binding(tmp_path):
    output = tmp_path / "perception"
    assert main(["run", "--scenario", "perception", "--output", str(output)]) == 0
    records = [
        json.loads(line) for line in (output / "traces/perception.jsonl").read_text().splitlines()
    ]
    np.testing.assert_allclose(
        [record["posterior"] for record in records], [0.405 / 0.46, 0.055 / 0.46]
    )
    metadata = json.loads((output / "scenarios/perception.json").read_text())
    assert list(metadata["models"]) == ["models/perception.md"]
    assert len(metadata["models"]["models/perception.md"]) == 64
    assert metadata["compiled_models"] == ["compiled-models/perception.json"]
    compiled = json.loads((output / metadata["compiled_models"][0]).read_text())
    assert compiled["source_sha256"] == metadata["models"]["models/perception.md"]
    assert compiled["pomdp"]["initial_parameterization"]["D"] == [0.45, 0.55]
    assert compiled["graph"]["variables"]
    manifest = json.loads((output / "artifacts.json").read_text())
    assert Path("traces/perception.jsonl").as_posix() in manifest["files"]


def test_edited_gnn_drives_the_scenario_and_is_saved_with_its_results(tmp_path, caplog):
    from step_by_step.gnn_models import MODELS

    edited = tmp_path / "disc.md"
    model = (
        (MODELS / "perception.md")
        .read_text()
        .replace("ObservedOutcomes={(0)}", "ObservedOutcomes={(1)}")
    )
    edited.write_text(model)
    output = tmp_path / "disc-run"
    args = ["run", "--scenario", "perception", "--model", str(edited)]
    assert main([*args, "--output", str(output)]) == 0
    observed = json.loads((output / "traces/perception.jsonl").read_text().splitlines()[0])
    assert observed["posterior"] == pytest.approx(1 / 12)
    metadata = json.loads((output / "scenarios/perception.json").read_text())
    snapshot = (output / metadata["model_override"]).read_bytes()
    assert snapshot == edited.read_bytes()
    assert metadata["models"][metadata["model_override"]] == sha256(snapshot).hexdigest()
    compiled = json.loads((output / metadata["compiled_models"][0]).read_text())
    assert compiled["source_sha256"] == sha256(snapshot).hexdigest()

    edited.write_text(model.replace("D={(0.45, 0.55)}", "D={(0.45, 0.25)}"))
    failed = tmp_path / "invalid-model-run"
    assert main([*args, "--output", str(failed)]) == 1
    assert not failed.exists()
    message = caplog.text
    assert "GNN-E007" in message
    assert "D: prior sums to 0.7" in message
    assert f"{edited}: GNN-E007" in message
    assert "Compare it with models/perception.md" in message


def test_lesson_runs_only_its_bound_scenarios(tmp_path):
    output = tmp_path / "foundations"
    assert main(["lesson", "foundations", "--output", str(output)]) == 0
    lesson = json.loads((output / "lesson.json").read_text())
    cases = {path.stem for path in (output / "traces").glob("*.jsonl")}
    assert (
        cases == set(lesson["scenarios"]) == {"perception", "perception-figure3", "appendix-rain"}
    )
    assert (output / "models/perception.md").is_file()
    artifact_files = json.loads((output / "artifacts.json").read_text())["files"]
    assert {
        "lesson.json",
        "models/perception.md",
        "compiled-models/perception.json",
    } <= artifact_files.keys()


def test_published_policy_costs_are_computed_from_native_forecasts():
    first, second = policy_costs()["trace"]
    assert first["risk_outcome_prediction"] == pytest.approx([0.82, 0.18])
    assert second["risk_outcome_prediction"] == pytest.approx([0.5, 0.5])
    assert first["risk"] == pytest.approx(2.408606420911068)
    assert second["risk"] == pytest.approx(7.30685276317247)
    assert first["ambiguity"] == pytest.approx(0.6557507426621496)
    assert second["ambiguity"] == pytest.approx(0.5176633478852948)


def test_novelty_changes_without_changing_predictions():
    points = novelty()["trace"]
    score = np.array([point["parameter_information"] for point in points])
    assert score[0] > 0
    np.testing.assert_allclose(score / score[0], [1, 0.1, 0.01])
    assert points[0]["outcome_prediction"] == points[2]["outcome_prediction"]


def test_prediction_script_and_equation_variants_are_finite_and_normalized():
    divided, softmaxed = prediction_error()["trace"]
    for row in (divided, softmaxed):
        np.testing.assert_allclose(sum(row["posterior"]), 1)
        assert np.isfinite(row["prediction_error"]).all()
    assert divided["backward_message"] != softmaxed["backward_message"]


def test_svg_clip_ids_are_stable_with_links_preserved(tmp_path):
    first = tmp_path / "first.svg"
    second = tmp_path / "second.svg"
    artwork = '<svg><g id="mark" clip-path="url(#{})"/><defs><clipPath id="{}"/></defs></svg>'
    for path, renderer_id in ((first, "pfa77e314ee"), (second, "pcc9f7c0492")):
        path.write_text(artwork.format(renderer_id, renderer_id))
        _stable_svg_clip_ids(path)
    assert first.read_bytes() == second.read_bytes()
    assert 'id="mark"' in first.read_text()
    assert 'clip-path="url(#tutorial-clip-1)"' in first.read_text()


def test_native_gnn_compilation_is_stable():
    from step_by_step.model_exports import export_model

    compiled = export_model("explore_exploit")
    assert compiled == export_model("explore_exploit")
    assert compiled["graph"]["time_specification"]["horizon"] == 3
    assert len(compiled["pomdp"]["initial_parameterization"]["V_controls"]) == 2


def test_every_compiled_graph_keeps_authored_arrays_rectangular_and_numeric():
    from step_by_step.gnn_models import MODELS
    from step_by_step.model_exports import export_model

    names = sorted(path.stem for path in MODELS.glob("*.md"))
    assert names
    for name in names:
        compiled = export_model(name)
        assert compiled["graph"]["version"] == "1"
        for parameter in compiled["graph"]["parameters"]:
            if isinstance(parameter["value"], list):
                array = np.array(parameter["value"], dtype=float)
                assert np.isfinite(array).all(), (name, parameter["name"])
    hierarchy = export_model("auditory_hierarchy")["graph"]["parameters"]
    shapes = {item["name"]: np.shape(item["value"]) for item in hierarchy}
    assert shapes["A_tone"] == (2, 4, 6, 3)


def test_published_five_policy_hint_witness_matches_rounded_article_numbers():
    from step_by_step.supplement import paper_hint_precision

    first = paper_hint_precision()["summary"][0]
    np.testing.assert_allclose(
        first["policy_prior"], [0.0417, 0.8332, 0.0418, 0.0417, 0.0417], atol=0.00005
    )
    np.testing.assert_allclose(first["policy_posterior"], [0, 0.9523, 0.0477, 0, 0], atol=0.00005)
    np.testing.assert_allclose(
        [first["efe_prediction_error"], first["beta_after"], first["gamma_after"]],
        [0.3567, 0.8216, 1.2171],
        atol=0.00005,
    )


def test_weather_tables_take_the_sky_prior_from_the_native_model():
    from step_by_step.appendix import load_model, stochastic
    from step_by_step.tables import table_rows

    declared = stochastic(load_model("rain_probability"), "D", (2,))
    for table in ("a1", "a2"):
        prior = table_rows(table)[-1]
        assert prior["outcome"] == "prior sky"
        assert (prior["cloudy"], prior["clear"]) == pytest.approx(tuple(declared), abs=1e-12)
    assert all(
        value == round(value, 12)
        for row in table_rows("a2")
        for value in row.values()
        if isinstance(value, float)
    )


def test_validate_rejects_a_model_that_fails_strict_validation_or_normalization(tmp_path):
    from step_by_step.cli import _cmd_validate
    from step_by_step.gnn_models import MODELS

    source = (MODELS / "perception.md").read_text()
    cases = {
        "sound": (source, None),
        "shape": (
            source.replace("A[2,2,type=float]", "A[3,2,type=float]"),
            r"perception\.md fails strict GNN validation",
        ),
        "prior": (source.replace("D={(0.45, 0.55)}", "D={(0.45, 0.25)}"), "GNN-E007"),
    }
    for name, (text, message) in cases.items():
        models = tmp_path / name
        models.mkdir()
        (models / "perception.md").write_text(text)
        if message is None:
            assert _cmd_validate(None, models) == 0
        else:
            with pytest.raises(ValueError, match=message):
                _cmd_validate(None, models)


def test_edited_model_with_a_misdeclared_shape_is_refused_before_it_runs(tmp_path, caplog):
    from step_by_step.gnn_models import MODELS

    edited = tmp_path / "disc.md"
    source = (MODELS / "perception.md").read_text()
    assert "A[2,2,type=float]" in source
    edited.write_text(source.replace("A[2,2,type=float]", "A[3,2,type=float]"))
    output = tmp_path / "misdeclared"

    status = main(
        ["run", "--scenario", "perception", "--model", str(edited), "--output", str(output)]
    )

    assert status == 1
    assert not output.exists()
    assert "fails strict GNN validation" in caplog.text
    assert "models/perception.md" in caplog.text


def test_scenario_records_separate_archived_draws_from_fresh_and_absent_ones(tmp_path):
    cases = (
        ("learning-rs3", [], "archived-reference-draws"),
        ("learning-rs3", ["--seed", "5"], "seeded-generator"),
        ("perception", [], "none"),
    )
    for number, (scenario, extra, expected) in enumerate(cases):
        output = tmp_path / f"run-{number}"
        assert main(["run", "--scenario", scenario, *extra, "--output", str(output)]) == 0
        record = json.loads((output / f"scenarios/{scenario}.json").read_text())
        assert record["random_source"] == expected
        manifest = json.loads((output / "artifacts.json").read_text())
        assert manifest["source_clean"] in {True, False}


def test_list_marks_the_scenarios_that_accept_an_edited_model(capsys):
    assert main(["list"]) == 0
    lines = capsys.readouterr().out.splitlines()
    marked = {line.split()[0] for line in lines if line.endswith("[--model]")}
    assert {"perception", "hmm", "explore-averse", "auditory-standard"} <= marked
    assert "figure17" not in marked
    assert "fitting" not in marked


def test_validate_reports_only_its_summary(capsys, caplog):
    with caplog.at_level("INFO"):
        assert main(["validate"]) == 0
    assert capsys.readouterr().out.count("\n") == 1
    assert "Inferred num_actions" not in caplog.text


def test_fit_command_writes_estimates_for_each_participant(tmp_path):
    data = tmp_path / "one-trial.csv"
    data.write_text(
        "participant,trial,decision,action,outcome\nexample,1,1,hint,left\nexample,1,2,left,win\n"
    )
    output = tmp_path / "fit"

    assert main(["fit", "--data", str(data), "--output", str(output)]) == 0

    fits = json.loads((output / "fits.json").read_text())
    assert set(fits) == {"example"}
    assert set(fits["example"]["estimates"]) == {"alpha", "rs", "eta"}
    assert len(fits["example"]["interval"]) == 2
    assert fits["example"]["fitted_parameters"] == ["alpha", "rs"]
    assert fits["example"]["fixed_parameters"] == ["eta"]
    assert len(fits["example"]["interval"][0]) == len(fits["example"]["fitted_parameters"])


def test_coverage_catalog_rejects_an_unexpected_entry(monkeypatch):
    from step_by_step import cli

    real = cli._read

    def with_extra(name):
        value = real(name)
        if name == "coverage":
            value = [*value, {**value[0], "id": "figure-99"}]
        return value

    monkeypatch.setattr(cli, "_read", with_extra)
    with pytest.raises(ValueError, match="Unexpected: \\['figure-99'\\]"):
        _definitions()


def test_bundled_witnesses_must_match_the_verified_hashes(tmp_path):
    from step_by_step.reference import REPORT, ROOT, bundle_spm_evidence

    witnesses = tmp_path / "witnesses"
    witnesses.mkdir()
    for name in json.loads((ROOT / "catalog" / REPORT).read_text())["witness_sha256"]:
        (witnesses / name).write_bytes(b"not the archived file")
    output = tmp_path / "bundle"
    output.mkdir()

    with pytest.raises(ValueError, match="witness does not match the verified comparison"):
        bundle_spm_evidence(output, witnesses)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("\nalpha: 32\n", "\nalpha: thirty-two\n", "ModelParameters value alpha must be a number"),
        ("omega: 1", "omega: 0", "omega must be in"),
        (
            "process_likelihoods: ",
            "process_likelihoods: A_hint,",
            "process_likelihoods must list 3 tensor names",
        ),
    ],
)
def test_edited_model_parameters_fail_with_the_parameter_named(tmp_path, caplog, old, new, message):
    from step_by_step.gnn_models import MODELS

    source = (MODELS / "explore_exploit.md").read_text()
    assert source.count(old) == 1
    edited = tmp_path / "edited.md"
    edited.write_text(source.replace(old, new))

    status = main(
        [
            "run",
            "--scenario",
            "explore-averse",
            "--model",
            str(edited),
            "--output",
            str(tmp_path / "run"),
        ]
    )

    assert status == 1
    assert message in caplog.text
    assert not (tmp_path / "run").exists()


def test_a_bundle_staged_inside_the_checkout_does_not_count_as_a_source_change():
    import shutil

    from step_by_step.cli import ROOT, _source_clean

    before = _source_clean()
    if before is None:
        pytest.skip("the sources are not in a Git checkout")
    scratch = ROOT / ".staged-bundle-test"
    try:
        (scratch / "bundle").mkdir(parents=True)
        (scratch / "bundle" / "artifacts.json").write_text("{}")
        assert _source_clean() is False
        assert _source_clean(scratch / "bundle") == before
    finally:
        shutil.rmtree(scratch)


def test_build_checks_the_renderer_before_the_scientific_work(tmp_path, monkeypatch, caplog):
    monkeypatch.delenv("TEMPLATE_ROOT", raising=False)

    assert main(["build", "--output", str(tmp_path / "bundle")]) == 1
    assert "Set TEMPLATE_ROOT" in caplog.text
    assert "--scientific-only" in caplog.text
    assert not list(tmp_path.iterdir())


def test_auditory_override_needs_a_role_and_replaces_only_that_level(tmp_path, caplog):
    from step_by_step.gnn_models import MODELS

    source = (MODELS / "auditory_hierarchy.md").read_text()
    old = "ScheduleStandard={(2, 2, 2, 2, 2, 2, 2, 2, 2, 2)}"
    assert source.count(old) == 1
    edited = tmp_path / "sequence.md"
    edited.write_text(source.replace(old, "ScheduleStandard={(2, 2, 2, 2, 2, 2, 2, 2, 2, 0)}"))
    run = ["run", "--scenario", "auditory-standard", "--model", str(edited)]

    assert main([*run, "--output", str(tmp_path / "no-role")]) == 1
    assert "Choose --model-role upper or lower" in caplog.text
    assert main([*run, "--model-role", "upper", "--output", str(tmp_path / "upper")]) == 0

    rows = (tmp_path / "upper/summaries/auditory-standard.csv").read_text().splitlines()
    header = rows[0].split(",")
    last = dict(zip(header, rows[-1].split(","), strict=True))
    assert (last["trial"], last["true_sequence"]) == ("10", "0")
    record = json.loads((tmp_path / "upper/scenarios/auditory-standard.json").read_text())
    saved = (tmp_path / "upper/models/auditory_hierarchy.md").read_text()
    assert "ScheduleStandard={(2, 2, 2, 2, 2, 2, 2, 2, 2, 0)}" in saved
    assert (tmp_path / "upper/models/auditory_tone.md").read_bytes() == (
        MODELS / "auditory_tone.md"
    ).read_bytes()
    assert record["model_override"] == "models/auditory_hierarchy.md"


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["run", "--scenario", "perception", "--bma-mode", "literal"], "--bma-mode is available"),
        (["run", "--scenario", "perception", "--seed", "-1"], "seed must be non-negative"),
        (["run", "--scenario", "perception", "--model-role", "upper"], "--model-role requires"),
        (["run", "--scenario", "nope"], "Unknown scenario 'nope'"),
        (["run", "--scenario", "figure17", "--seed", "3"], "archived Octave seeds, 20220204 or 7"),
        (["lesson", "nope"], "Unknown lesson 'nope'"),
        (["lesson", "--output", "somewhere"], "Choose a lesson identifier"),
    ],
)
def test_misused_options_are_explained_and_write_nothing(
    tmp_path, monkeypatch, caplog, arguments, message
):
    monkeypatch.chdir(tmp_path)

    assert main(arguments) == 1
    assert message in caplog.text
    assert not list(tmp_path.iterdir())


def test_one_revision_names_the_companion_scripts_everywhere():
    from step_by_step.gnn_models import MODELS
    from step_by_step.reference import COMPANION_REVISION

    cited = {
        line.split(":", 1)[1].strip()
        for path in MODELS.glob("*.md")
        for line in path.read_text().splitlines()
        if line.startswith("source_commit:")
    }
    assert cited == {COMPANION_REVISION}
    root = MODELS.parent
    assert COMPANION_REVISION in (root / "README.md").read_text()
    assert COMPANION_REVISION in (root / "docs/reproducibility/numerical-parity.md").read_text()


def test_every_reference_runner_stamps_the_spm_revision_the_comparators_require():
    import re

    from step_by_step.reference import SPM_REVISION

    scripts = Path(__file__).resolve().parents[1] / "scripts"
    stamped = {
        runner.name: re.findall(r"'spm_revision',\s*'([0-9a-f]{40})'", runner.read_text())
        for runner in sorted(scripts.glob("run_spm_*.m"))
    }
    stamping = {name: found for name, found in stamped.items() if found}
    assert len(stamping) == 5  # the optimizer runner copies the revision from the flat witness
    assert set(map(tuple, stamping.values())) == {(SPM_REVISION,)}
    assert SPM_REVISION in (scripts.parent / "docs/reproducibility/numerical-parity.md").read_text()


def test_the_archived_figure17_seeds_agree_across_catalog_and_gate():
    import re

    root = Path(__file__).resolve().parents[1]
    inputs = json.loads((root / "catalog/spm-figure17-inputs.json").read_text())
    report = json.loads((root / "catalog/spm-figure17.json").read_text())
    gate = re.search(r"for seed in ([0-9 ]+); do", (root / "scripts/local_ci.sh").read_text())
    assert gate is not None, "local_ci.sh no longer loops over the Figure 17 seeds"
    assert list(inputs["seeds"]) == list(report["results_by_seed"]) == gate.group(1).split()


def test_strict_fit_fails_when_an_optimizer_stops_early(tmp_path, monkeypatch, caplog):
    from dataclasses import replace

    from step_by_step import fitting

    data = tmp_path / "one-trial.csv"
    data.write_text(
        "participant,trial,decision,action,outcome\nexample,1,1,hint,left\nexample,1,2,left,win\n"
    )
    real = fitting.fit_behavior
    monkeypatch.setattr(
        fitting, "fit_behavior", lambda *a, **k: replace(real(*a, **k), converged=False)
    )

    assert main(["fit", "--data", str(data), "--output", str(tmp_path / "lenient")]) == 0
    assert main(["fit", "--data", str(data), "--strict", "--output", str(tmp_path / "strict")]) == 1
    assert "--strict: 1 fit(s) stopped before converging (example)" in caplog.text
    assert json.loads((tmp_path / "strict/fits.json").read_text())["example"]["converged"] is False
