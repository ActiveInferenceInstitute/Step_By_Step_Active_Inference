"""Regressions for the Section 7 behavioral inversion and uncertainty checks."""

import numpy as np
import pytest

from step_by_step import fitting
from step_by_step.simulations import replay_explore, simulate_explore


def test_load_behavior_orders_rows_and_uses_observations_only(tmp_path):
    path = tmp_path / "behavior.csv"
    path.write_text(
        "participant,trial,decision,action,outcome\n"
        "s1,2,2,start,none\n"
        "s2,1,1,start,none\n"
        "s1,1,2,left,loss\n"
        "s1,2,1,right,win\n"
        "s1,1,1,hint,left\n"
        "s2,1,2,start,none\n"
    )
    assert fitting.load_behavior_csv(path) == {
        "s1": [
            {"actions": [1, 2], "outcomes": [0, 0]},
            {"actions": [3, 0], "outcomes": [1, 0]},
        ],
        "s2": [{"actions": [0, 0], "outcomes": [0, 0]}],
    }


@pytest.mark.parametrize(
    ("body", "error"),
    [
        ("s,1,2,left,win\n", "needs decisions"),
        ("s,1,1,hint,left\ns,1,1,hint,right\n", "duplicate"),
        ("s,1,1,hint,loss\n", "invalid behavior"),
        ("s,1,1,start,none\ns,1,2,left,win\n", "inadmissible"),
        ("s,2,1,start,none\ns,2,2,start,none\n", "without gaps; missing 1$"),
        (
            "s,900000000,1,start,none\ns,900000000,2,start,none\n",
            "missing 1, 2, 3, 4, 5 and 899999994 more$",
        ),
        ("s,\u0663,1,start,none\n", "trial and decision must be whole numbers"),
    ],
)
def test_load_behavior_rejects_unreplayable_rows(tmp_path, body, error):
    path = tmp_path / "behavior.csv"
    path.write_text("participant,trial,decision,action,outcome\n" + body)
    with pytest.raises(ValueError, match=error):
        fitting.load_behavior_csv(path)


def test_laplace_evidence_matches_an_integrable_gaussian_likelihood(monkeypatch):
    likelihood_center = np.log([4.0, 8.0])
    likelihood_variance = 0.16

    def quadratic_log_likelihood(_trials, *, alpha, rs, eta, inference_mode):
        assert eta == 0.5
        assert inference_mode == "reduced-exact-context"
        error = np.log([alpha, rs]) - likelihood_center
        return -0.5 * (error @ error) / likelihood_variance

    monkeypatch.setattr(fitting, "replay_explore", quadratic_log_likelihood)
    fit = fitting.fit_behavior([{}])
    prior = fitting.PRIOR[:2]
    prior_variance = fitting.PRIOR_VARIANCE
    expected_variance = 1 / (1 / prior_variance + 1 / likelihood_variance)
    expected_position = expected_variance * (
        prior / prior_variance + likelihood_center / likelihood_variance
    )
    delta = prior - likelihood_center
    joint_variance = prior_variance + likelihood_variance
    expected_evidence = -0.5 * (delta @ delta) / joint_variance + np.log(
        likelihood_variance / joint_variance
    )
    assert fit.converged
    assert not fit.regularized
    np.testing.assert_allclose(fit.position, expected_position, atol=1e-4)
    np.testing.assert_allclose(fit.covariance, np.eye(2) * expected_variance, atol=1e-8)
    assert fit.log_evidence == pytest.approx(expected_evidence, abs=1e-8)
    assert fit.trajectory[-1]["log_joint_kernel"] > fit.trajectory[0]["log_joint_kernel"]


def test_random_effects_comparison_uses_paired_subject_evidence():
    equal = fitting.compare_models(np.zeros((12, 2)))
    np.testing.assert_allclose(equal["protected_exceedance"], [0.5, 0.5])
    paired = np.array([[75.0, 60.0]] * 18 + [[-12.0, -3.0]] * 2)
    result = fitting.compare_models(paired)
    assert result["expected_frequencies"][0] > 0.8
    assert result["protected_exceedance"][0] > 0.95
    swapped = fitting.compare_models(paired[:, ::-1])
    np.testing.assert_allclose(
        result["protected_exceedance"], swapped["protected_exceedance"][::-1]
    )


def test_random_effects_comparison_refuses_an_unconverged_answer(monkeypatch):
    paired = np.array([[75.0, 60.0]] * 18 + [[-12.0, -3.0]] * 2)
    monkeypatch.setattr(fitting, "COMPARISON_UPDATES", 1)
    for spm in (False, True):
        with pytest.raises(RuntimeError, match="did not converge within 1 updates"):
            fitting.compare_models(paired, spm=spm)


def test_group_reduction_keeps_a_subject_level_group_effect():
    group = np.array([-0.5] * 3 + [0.5] * 3)
    age = np.array([-1, 0, 1, -1, 0, 1])
    fits = [
        fitting.FitResult(
            position=fitting.PRIOR + [0, 0.6 * indicator, 0],
            covariance=np.eye(3) * 0.015,
            log_evidence=0.0,
            log_likelihood=0.0,
            converged=True,
            regularized=False,
            trajectory=(),
        )
        for indicator in group
    ]
    effects = fitting.group_effects(fits, np.column_stack([np.ones(6), group, age]))
    assert effects["full"]["mean"][1][1] > 0.55
    assert effects["reduced"]["active"][1] == [False, True, False]
    assert effects["reduced"]["relative_log_evidence"] > 0.0


def test_fit_scores_the_simulated_choices_without_hidden_context():
    trials = simulate_explore(125, n_trials=6, alpha=4, rs=6, eta=0.5, reversal=True)["trials"]
    observed = [{key: row[key] for key in ("actions", "outcomes")} for row in trials]
    original = replay_explore(trials, alpha=4, rs=6, eta=0.5)
    replayed = replay_explore(observed, alpha=4, rs=6, eta=0.5)
    assert replayed == pytest.approx(original)
    fit = fitting.fit_behavior(observed)
    predicted = fitting.posterior_predictive(observed, fit)
    assert np.isfinite(fit.log_evidence)
    assert np.all(np.linalg.eigvalsh(fit.covariance) > 0)
    assert predicted.shape == (6, 2)
    assert np.all((predicted > 0) & (predicted <= 1))


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ("p,1,1,Hint,left", r"unknown action 'Hint'; use start, hint, left, right"),
        ("p,1,1,hint,win", r"outcome 'win' cannot follow 'hint'; use left or right"),
    ],
)
def test_load_behavior_names_the_admissible_labels(tmp_path, row, message):
    path = tmp_path / "choices.csv"
    path.write_text(f"participant,trial,decision,action,outcome\n{row}\n")

    with pytest.raises(ValueError, match=f"line 2: {message}"):
        fitting.load_behavior_csv(path)


def test_load_behavior_reports_the_header_it_found(tmp_path):
    path = tmp_path / "choices.csv"
    path.write_text("subject,trial\n")

    with pytest.raises(ValueError, match="but found subject,trial"):
        fitting.load_behavior_csv(path)


def test_load_behavior_asks_for_utf8_instead_of_failing_on_a_byte(tmp_path):
    path = tmp_path / "latin1.csv"
    path.write_bytes(
        b"participant,trial,decision,action,outcome\nRen\xe9,1,1,hint,left\nRen\xe9,1,2,left,win\n"
    )
    with pytest.raises(ValueError, match="UTF-8"):
        fitting.load_behavior_csv(path)
