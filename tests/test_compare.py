import json
from pathlib import Path

import pytest

from step_by_step.cli import main
from step_by_step.compare import _recorded_model, _same, compare_runs

MODELS = Path(__file__).resolve().parents[1] / "models"


@pytest.fixture(scope="module")
def disc_runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("compare")
    edited = root / "disc.md"
    edited.write_text(
        (MODELS / "perception.md")
        .read_text(encoding="utf-8")
        .replace("ObservedOutcomes={(0)}", "ObservedOutcomes={(1)}"),
        encoding="utf-8",
    )
    assert main(["run", "--scenario", "perception", "--output", str(root / "baseline")]) == 0
    assert (
        main(
            [
                "run",
                "--scenario",
                "perception",
                "--model",
                str(edited),
                "--output",
                str(root / "run"),
            ]
        )
        == 0
    )
    return root / "baseline", root / "run"


def test_recorded_model_paths_must_stay_in_the_run(tmp_path):
    run = tmp_path / "run"
    (run / "models").mkdir(parents=True)
    model = run / "models" / "perception.md"
    model.write_text("model\n", encoding="utf-8")
    assert _recorded_model(run, "models/perception.md").read_text(encoding="utf-8") == "model\n"

    outside = tmp_path / "outside.md"
    outside.write_text("outside secret\n", encoding="utf-8")
    (run / "models" / "escape.md").symlink_to(outside)
    for escaped in ("../../etc/passwd", "/etc/passwd", "..\\..\\x", "models/../../x"):
        with pytest.raises(ValueError, match="Invalid recorded model path"):
            _recorded_model(run, escaped)
    with pytest.raises(ValueError, match="Invalid recorded model path"):
        _recorded_model(run, "models/escape.md")


def test_same_handles_oversized_integers_and_nonfinite_values():
    huge = 10**400
    assert _same(huge, huge)
    assert not _same(huge, huge + 1)
    assert _same(str(huge), str(huge))
    assert not _same(str(huge), str(huge + 1))
    assert not _same(huge, float("inf"))
    assert _same(float("inf"), float("inf"))
    assert not _same(float("inf"), float("-inf"))
    assert not _same(float("inf"), 1.0)
    assert _same(float("nan"), float("nan"))
    assert not _same(float("nan"), 0.0)
    assert not _same(float("nan"), float("inf"))


def test_compare_rejects_symlinked_scenario_records_and_models(tmp_path):
    outside_record = tmp_path / "outside.json"
    outside_record.write_text(json.dumps({"title": "outside", "models": {}}), encoding="utf-8")
    linked = tmp_path / "linked"
    (linked / "scenarios").mkdir(parents=True)
    (linked / "scenarios" / "perception.json").symlink_to(outside_record)
    with pytest.raises(ValueError, match="Invalid scenario record path"):
        compare_runs(linked, linked)

    secret = tmp_path / "secret.md"
    secret.write_text("outside secret\n", encoding="utf-8")
    baseline, edited = tmp_path / "baseline", tmp_path / "edited"
    for run, digest in ((baseline, "before"), (edited, "after")):
        (run / "scenarios").mkdir(parents=True)
        (run / "models").mkdir()
        (run / "scenarios" / "perception.json").write_text(
            json.dumps({"title": "perception", "models": {"models/perception.md": digest}}),
            encoding="utf-8",
        )
        (run / "models" / "perception.md").write_text("model\n", encoding="utf-8")
    (edited / "models" / "perception.md").unlink()
    (edited / "models" / "perception.md").symlink_to(secret)
    with pytest.raises(ValueError, match="Invalid recorded model path"):
        compare_runs(baseline, edited)


def test_compare_rejects_symlinked_fit_summaries(tmp_path):
    secret = tmp_path / "outside-fits.json"
    secret.write_text(
        json.dumps({"example": {"fitted_parameters": ["outside secret"], "estimates": {}}}),
        encoding="utf-8",
    )
    baseline, edited = tmp_path / "baseline", tmp_path / "edited"
    for run in (baseline, edited):
        run.mkdir()
        (run / "fits.json").symlink_to(secret)
    with pytest.raises(ValueError, match="Invalid fit summary path") as error:
        compare_runs(baseline, edited)
    assert "outside secret" not in str(error.value)


@pytest.mark.parametrize(
    ("relative", "kind"),
    [("summaries/perception.csv", "summary"), ("traces/perception.jsonl", "trace")],
)
def test_compare_rejects_symlinked_summary_and_trace_files(tmp_path, relative, kind):
    secret = tmp_path / "outside-secret"
    secret.write_text("outside secret\n", encoding="utf-8")
    baseline, edited = tmp_path / "baseline", tmp_path / "edited"
    for run, digest in ((baseline, "before"), (edited, "after")):
        (run / "scenarios").mkdir(parents=True)
        (run / "models").mkdir()
        (run / "scenarios" / "perception.json").write_text(
            json.dumps({"title": "perception", "models": {"models/perception.md": digest}}),
            encoding="utf-8",
        )
        (run / "models" / "perception.md").write_text("model\n", encoding="utf-8")
    link = edited / relative
    link.parent.mkdir()
    link.symlink_to(secret)
    with pytest.raises(ValueError, match=f"Invalid {kind} path") as error:
        compare_runs(baseline, edited)
    assert "outside secret" not in str(error.value)


@pytest.mark.parametrize(
    "edited_record",
    [
        pytest.param({"title": "perception"}, id="models-missing"),
        pytest.param(
            {"title": "perception", "models": ["models/perception.md"]},
            id="models-not-mapping",
        ),
        pytest.param([], id="record-not-object"),
    ],
)
def test_compare_reports_malformed_scenario_models_cleanly(tmp_path, caplog, edited_record):
    baseline, edited = tmp_path / "baseline", tmp_path / "edited"
    baseline_record = {
        "title": "perception",
        "models": {"models/perception.md": "before"},
    }
    for run, record in ((baseline, baseline_record), (edited, edited_record)):
        (run / "scenarios").mkdir(parents=True)
        (run / "scenarios" / "perception.json").write_text(json.dumps(record), encoding="utf-8")
    caplog.clear()
    assert main(["compare", str(baseline), str(edited)]) == 1
    assert "does not record a models mapping" in caplog.text


def test_compare_preserves_changed_model_lines_starting_with_diff_markers(tmp_path):
    baseline, edited = tmp_path / "baseline", tmp_path / "edited"
    for run, digest, text in (
        (baseline, "before", "keep\n-- removed model note\nshared\n"),
        (edited, "after", "keep\nshared\n++ added model note\n"),
    ):
        (run / "scenarios").mkdir(parents=True)
        (run / "models").mkdir()
        (run / "scenarios" / "perception.json").write_text(
            json.dumps({"title": "perception", "models": {"models/perception.md": digest}}),
            encoding="utf-8",
        )
        (run / "models" / "perception.md").write_text(text, encoding="utf-8")
    report = compare_runs(baseline, edited)
    assert "    --- removed model note" in report
    assert "    +++ added model note" in report


def test_compare_handles_oversized_integers_and_nonfinite_summary_values(tmp_path):
    huge = 10**400
    baseline, edited = tmp_path / "baseline", tmp_path / "edited"
    for run, posterior, score, other in (
        (baseline, huge, "Infinity", "NaN"),
        (edited, huge + 1, "-Infinity", "0.5"),
    ):
        (run / "scenarios").mkdir(parents=True)
        (run / "scenarios" / "perception.json").write_text(
            json.dumps({"title": "perception", "models": {}}),
            encoding="utf-8",
        )
        (run / "summaries").mkdir()
        (run / "summaries" / "perception.csv").write_text(
            "state,posterior,same_huge,score,other\n"
            f"concave,{posterior},{huge},{score},{other}\n",
            encoding="utf-8",
        )
    report = "\n".join(compare_runs(baseline, edited))
    assert f"posterior {huge} -> {huge + 1}" in report
    assert "same_huge" not in report
    assert "score inf -> -inf" in report
    assert "other nan -> 0.5" in report


def test_compare_names_the_edited_line_and_the_cells_it_moved(disc_runs, capsys):
    capsys.readouterr()
    assert main(["compare", *map(str, disc_runs)]) == 0
    report = capsys.readouterr().out
    assert "-ObservedOutcomes={(0)}" in report
    assert "+ObservedOutcomes={(1)}" in report
    assert "row 1 (state=concave): likelihood 0.9 -> 0.1; posterior 0.880435 -> 0.0833333" in report
    assert "evidence 0.46 -> 0.54" in report
    assert "record 2: likelihood, posterior, evidence" in report


def test_compare_prints_both_values_of_a_requested_trace_field(disc_runs):
    report = compare_runs(*disc_runs, fields=["posterior"])
    start = report.index("  record 1, posterior:")
    assert report[start + 1 : start + 3] == ["    baseline 0.880435", "    edited   0.0833333"]


def test_identical_runs_report_no_change(disc_runs):
    report = compare_runs(disc_runs[0], disc_runs[0])
    assert "  Both runs used identical models." in report
    assert "  No summary value changed." in report
    assert "  No trace field changed." in report


def test_rounding_noise_is_not_reported_and_small_changes_keep_their_digits(disc_runs, tmp_path):
    def copy(name, posterior):
        run = tmp_path / name
        for relative in ("scenarios/perception.json", "models/perception.md"):
            (run / relative).parent.mkdir(parents=True, exist_ok=True)
            (run / relative).write_bytes((disc_runs[0] / relative).read_bytes())
        (run / "summaries").mkdir()
        (run / "summaries/perception.csv").write_text(f"state,posterior\nconcave,{posterior}\n")
        return run

    base = copy("base", "0.8804347826086957")
    assert "  No summary value changed." in compare_runs(base, copy("noise", "0.8804347826086958"))
    report = compare_runs(base, copy("small", "0.8804347836086957"))
    assert "  row 1 (state=concave): posterior 0.880434783 -> 0.880434784" in report
    assert "  At least one run did not write this file." in report


def test_compare_explains_unusable_inputs(disc_runs, tmp_path, caplog):
    assert main(["compare", str(tmp_path / "missing"), str(disc_runs[1])]) == 1
    assert "is not a run directory" in caplog.text
    other = tmp_path / "other"
    assert main(["run", "--scenario", "appendix-rain", "--output", str(other)]) == 0
    with pytest.raises(ValueError, match="share no scenario"):
        compare_runs(disc_runs[0], other)
    with pytest.raises(ValueError, match="No trace record has a field named 'nope'"):
        compare_runs(*disc_runs, fields=["nope"])
    with pytest.raises(ValueError, match="Both runs must contain scenario 'hmm'"):
        compare_runs(*disc_runs, scenario="hmm")


def test_a_different_seed_is_called_out(disc_runs, tmp_path):
    run = tmp_path / "seeded"
    for path in disc_runs[1].rglob("*"):
        if path.is_file():
            target = run / path.relative_to(disc_runs[1])
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())
    record = run / "scenarios/perception.json"
    record.write_text(json.dumps({**json.loads(record.read_text()), "seed": 7}))
    assert any(line.startswith("  The seeds differ") for line in compare_runs(disc_runs[0], run))


def test_compare_sets_two_fits_of_the_same_choices_side_by_side(tmp_path):
    data = tmp_path / "one-trial.csv"
    reordered = tmp_path / "one-trial-reordered.csv"
    data.write_text(
        "participant,trial,decision,action,outcome\nexample,1,1,hint,left\nexample,1,2,left,win\n"
    )
    reordered.write_text(
        "participant,trial,decision,action,outcome\nexample,1,2,left,win\nexample,1,1,hint,left\n"
    )
    fixed, free = tmp_path / "fixed", tmp_path / "free"
    assert main(["fit", "--data", str(data), "--output", str(fixed)]) == 0
    assert main(["fit", "--data", str(reordered), "--estimate-eta", "--output", str(free)]) == 0

    report = compare_runs(fixed, free)

    assert report[:3] == [
        "Participant example",
        "  baseline fits alpha, rs",
        "  edited   fits alpha, rs, eta",
    ]
    fits = [json.loads((run / "fits.json").read_text())["example"] for run in (fixed, free)]
    assert fits[0]["history_sha256"] == fits[1]["history_sha256"]
    difference = fits[1]["log_evidence"] - fits[0]["log_evidence"]
    winner = "edited" if difference > 0 else "baseline"
    assert report[-1].startswith("  log evidence, edited minus baseline:")
    assert report[-1].endswith(f"(favors the {winner} fit)")
    with pytest.raises(ValueError, match="apply to scenario runs"):
        compare_runs(fixed, free, fields=["posterior"])


def test_compare_requires_matching_histories_and_reports_exact_ties(tmp_path):
    data = tmp_path / "one-trial.csv"
    header = "participant,trial,decision,action,outcome\n"
    baseline, edited = tmp_path / "baseline", tmp_path / "edited"
    data.write_text(header + "example,1,1,hint,left\nexample,1,2,left,win\n")
    assert main(["fit", "--data", str(data), "--output", str(baseline)]) == 0
    data.write_text(header + "example,1,1,right,loss\nexample,1,2,start,none\n")
    assert main(["fit", "--data", str(data), "--output", str(edited)]) == 0

    assert compare_runs(baseline, baseline)[-1] == "  log evidence, edited minus baseline: +0 (tie)"
    assert (
        compare_runs(baseline, edited)[-1]
        == "  Evidence comparison skipped because the behavioral histories differ."
    )

    path = edited / "fits.json"
    old_fit = json.loads(path.read_text())
    del old_fit["example"]["history_sha256"]
    path.write_text(json.dumps(old_fit))
    assert (
        compare_runs(baseline, edited)[-1]
        == "  Evidence comparison requires a history fingerprint from both fits."
    )


def test_a_trace_field_present_in_one_run_only_is_reported(disc_runs, tmp_path):
    run = tmp_path / "renamed"
    for path in disc_runs[0].rglob("*"):
        if path.is_file():
            target = run / path.relative_to(disc_runs[0])
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())
    trace = next((run / "traces").glob("perception*.jsonl"))
    records = [json.loads(line) for line in trace.read_text().splitlines()]
    dropped = next(iter(records[0]))
    records[0] = {"added_field": 1, **{k: v for k, v in records[0].items() if k != dropped}}
    trace.write_text("".join(json.dumps(record) + "\n" for record in records))
    report = "\n".join(compare_runs(disc_runs[0], run))
    assert f"{dropped} (baseline only)" in report
    assert "added_field (edited only)" in report
    assert "No trace field changed" not in report
    for field, side in ((dropped, "baseline"), ("added_field", "edited")):
        asked = "\n".join(compare_runs(disc_runs[0], run, fields=(field,)))
        assert f"only the {side} run records this field" in asked
        assert "The requested fields are identical" not in asked
