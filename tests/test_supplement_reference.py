"""Regression checks for companion-script numerical conventions."""

import runpy
from pathlib import Path

import numpy as np
import pytest

from step_by_step.appendix import appendix_static_script, run_appendix
from step_by_step.supplement import message_passing_script


def test_companion_static_offset_preserves_paper_and_script_answers():
    paper = run_appendix("appendix-static-exercise")["trace"]
    script = appendix_static_script()["trace"]
    np.testing.assert_allclose([row["posterior"] for row in paper], [12 / 13, 1 / 13])
    np.testing.assert_allclose(
        [row["posterior"] for row in script],
        [0.918531781557744, 0.081468218442256],
        rtol=0,
        atol=5e-13,
    )
    assert [row["script_log_offset"] for row in script] == [0.01, 0.01]


def test_message_passing_companion_offsets_and_observation_schedules():
    rows = message_passing_script()["trace"]
    protocols = {
        name: [row for row in rows if row["protocol"] == name]
        for name in ("all-observed", "sequential")
    }
    assert len(protocols["all-observed"]) == 32
    assert len(protocols["sequential"]) == 64
    assert {row["t"] for row in protocols["all-observed"]} == {2}
    assert {row["t"] for row in protocols["sequential"]} == {1, 2}
    np.testing.assert_allclose(
        protocols["all-observed"][-2]["posterior"],
        [0.9878047441344093, 0.012195255865590724],
        rtol=0,
        atol=5e-13,
    )
    first_prediction = protocols["sequential"][1]
    assert (first_prediction["t"], first_prediction["tau"], first_prediction["iteration"]) == (
        1,
        2,
        1,
    )
    np.testing.assert_allclose(
        first_prediction["prediction_error"],
        [-15.947319754675005, -14.848708466318424],
        rtol=0,
        atol=5e-13,
    )
    np.testing.assert_allclose(
        first_prediction["posterior"],
        [0.7499998124415425, 0.25000018755845743],
        rtol=0,
        atol=5e-13,
    )


def test_a_comparison_without_checked_quantities_cannot_pass(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    comparator = runpy.run_path(str(scripts / "compare_spm_reference.py"))

    with pytest.raises(ValueError, match="compared no quantities"):
        comparator["Checks"]("empty-case", 0, 7).result()
