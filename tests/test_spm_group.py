import numpy as np
import pytest

from step_by_step.figure17 import _source_average, run_figure17
from step_by_step.spm_group_average import average_spm_models
from step_by_step.spm_group_search import POSTERIOR_FLOOR, _gaussian_reduction, search_spm_bmr


def test_group_search_keeps_distinct_candidates_after_pruning():
    fit = {
        "mean": np.array([[2.0, 0.0]]),
        "covariance": np.diag([0.1, 0.1]),
        "prior_mean": np.zeros((1, 2)),
        "prior_covariance": np.eye(2),
    }
    search = search_spm_bmr(fit)

    np.testing.assert_array_equal(search["keep_masks"], [[0, 0], [0, 1], [1, 0], [1, 1]])
    np.testing.assert_array_equal(search["selected_keep"], [True, False])
    np.testing.assert_array_equal(search["averaging_candidate_indices"], [2, 3])
    for model in search["averaging_models"]:
        np.testing.assert_array_equal(model["keep"], [True, False])
    np.testing.assert_allclose(search["posterior"].sum(), 1)


def test_greedy_shortcut_prunes_then_searches_the_remaining_coefficients():
    fit = {
        "mean": np.r_[2.0, np.full(11, 0.05)],
        "covariance": np.diag(np.r_[0.02, np.full(11, 0.08)]),
        "prior_mean": np.r_[2.0, np.zeros(11)],
        "prior_covariance": np.eye(12) * 2,
    }
    search = search_spm_bmr(fit)

    shortcut, final = search["steps"]
    assert shortcut["skipped_subsets"]
    assert not final["skipped_subsets"]
    assert shortcut["drop_masks"].shape == (2, 8)
    np.testing.assert_array_equal(shortcut["candidate_indices"], np.arange(1, 9))
    np.testing.assert_array_equal(final["candidate_indices"], [0, 9, 10, 11])
    np.testing.assert_array_equal(search["averaging_candidate_indices"], np.arange(8, 16))


def test_retained_group_evidence_is_invariant_to_coefficient_order():
    rng = np.random.default_rng(1)
    basis = np.linalg.qr(rng.normal(size=(9, 9)))[0]
    covariance = (basis * np.geomspace(0.00008, 0.15, 9)) @ basis.T
    prior_covariance = np.diag(np.repeat([0.025, 0.12, 0.25], 3))
    mean, prior = rng.normal(size=(2, 9))
    kept = np.array([True, True, False, False, True, False, False, False, False])
    reduced = prior * kept
    reduced_covariance = prior_covariance * np.outer(kept, kept)
    reverse = np.arange(8, -1, -1)
    matrix_order = np.ix_(reverse, reverse)
    evidence, _, _ = _gaussian_reduction(
        mean,
        covariance,
        prior,
        prior_covariance,
        reduced,
        reduced_covariance,
        POSTERIOR_FLOOR,
        factorized_volume=True,
    )
    reversed_evidence, _, _ = _gaussian_reduction(
        mean[reverse],
        covariance[matrix_order],
        prior[reverse],
        prior_covariance[matrix_order],
        reduced[reverse],
        reduced_covariance[matrix_order],
        POSTERIOR_FLOOR,
        factorized_volume=True,
    )
    # The smallest singular directions of the explicit precision product
    # are almost lost when the large directions are factorized together.
    assert evidence == pytest.approx(reversed_evidence, abs=1e-10, rel=0)


def test_figure17_literal_cutoff_uses_native_reduced_densities():
    search = {
        "averaging_candidate_indices": [3, 7],
        "averaging_models": [
            {"mean": [[value]], "covariance": [[0.25]], "log_evidence": 0, "keep": [True]}
            for value in (2.0, 5.0)
        ],
    }
    literal = {
        "candidate_indices": [3, 7],
        "log_evidence": [0.0, 0.002],
        "stable_log_evidence": [0.0, 0.0],
        "product_condition_numbers": [1e10, 1e15],
    }
    inputs = {
        "literal_bma": literal,
        "model_masks": [[True], [True]],
        "spectra": [{"eigenvectors": [[1.0]], "retained": [True]}] * 2,
        "uniforms": [0.49975, 0.75],
        "normals": [1.0, -1.0],
    }
    stable = _source_average(search, inputs, 2)
    replay = _source_average(search, inputs, 2, bma_mode="literal")
    np.testing.assert_array_equal(stable["model_indices"], [0, 1])
    np.testing.assert_array_equal(replay["model_indices"], [1, 1])
    np.testing.assert_allclose(stable["draws"].ravel(), [2.5, 4.5])
    np.testing.assert_allclose(replay["draws"].ravel(), [5.5, 4.5])
    assert replay["evidence_source"] == "archived-spm-literal"
    assert [model["log_evidence"] for model in search["averaging_models"]] == [0, 0]

    literal["candidate_indices"] = [7, 3]
    with pytest.raises(ValueError, match="candidate order"):
        _source_average(search, inputs, 2, bma_mode="literal")
    literal["candidate_indices"] = [3, 7]
    literal["stable_log_evidence"] = [0.0, 0.01]
    with pytest.raises(ValueError, match="different stable baseline"):
        _source_average(search, inputs, 2, bma_mode="literal")


def test_figure17_literal_mode_requires_a_witness_archive():
    with pytest.raises(ValueError, match="requires an archived SPM evidence replay"):
        run_figure17(7, bma_mode="literal")


def test_group_average_replays_boundaries_and_consumes_structural_zero_draws():
    covariance = np.diag([0.0, 4.0])
    models = [
        {"mean": np.array([[mean, 2.0]]), "covariance": covariance, "log_evidence": 0}
        for mean in (1.0, 3.0)
    ]
    spectra = [{"eigenvalues": [0.0, 4.0], "eigenvectors": np.diag([1.0, -1.0])}] * 2
    inputs = {"samples": 2, "uniform_draws": [0.5, 0.75], "reference_spectra": spectra}
    average = average_spm_models(
        models, normal_draws=[100.0, 1.0, -100.0, -1.0], align_reference_draws=True, **inputs
    )

    np.testing.assert_array_equal(average["model_indices"], [0, 1])
    np.testing.assert_array_equal(average["normal_draw_counts"], [2, 2])
    np.testing.assert_array_equal(average["draws"], [[[1.0, 0.0]], [[3.0, 4.0]]])
    np.testing.assert_allclose(average["variance"], [[2.0, 8.0]])
    np.testing.assert_allclose(average["analytic_covariance"], np.diag([1.0, 4.0]))
    with pytest.raises(ValueError, match="unused"):
        average_spm_models(models, normal_draws=np.zeros(5), **inputs)
