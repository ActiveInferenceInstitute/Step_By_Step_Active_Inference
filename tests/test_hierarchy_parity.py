from dataclasses import replace

import numpy as np

from step_by_step.gnn_models import load_auditory_models
from step_by_step.hierarchy import filtered_log_activity, run_auditory_mmp


def test_hierarchy_carries_lower_counts_and_samples_in_spm_order():
    model = load_auditory_models()
    uniforms = np.linspace(0.001, 0.999, 400)
    result = run_auditory_mmp(
        model, 20220204, "standard", script_fields=True, random_draws=uniforms
    )
    assert result["random_draws_consumed"] == len(uniforms)

    first = result["trials"][0]
    second = result["trials"][1]
    expected = first["trace"][-1]["tone_prior_counts_after"]
    np.testing.assert_array_equal(second["trace"][0]["tone_prior_counts"], expected)
    np.testing.assert_allclose(second["trace"][0]["p_high_prior"], expected[0] / sum(expected))
    for factor, initial, learned in zip(
        ("phase", "report"),
        (model.phase_initial_counts, model.report_initial_counts),
        first["state_prior_counts_after"][1:],
        strict=True,
    ):
        posterior = np.asarray(first["trace"][-1]["state_beliefs"][factor][0])
        np.testing.assert_array_equal(learned, initial + posterior * (initial > 0))
    for row in first["trace"][:-2]:
        assert row["action_probabilities"] == [1.0, 0.0, 0.0]
    assert first["trace"][-1]["action_probabilities"] is None


def test_lower_learning_settings_are_independent_of_upper_settings():
    model = replace(load_auditory_models(), tone_eta=0)
    result = run_auditory_mmp(model, 20220204, "standard", script_fields=True)
    last = result["trials"][-1]
    np.testing.assert_array_equal(
        last["trace"][-1]["tone_prior_counts_after"], model.tone_initial_counts
    )
    np.testing.assert_array_equal(
        last["trace"][-1]["tone_likelihood_counts_after"], model.tone_likelihood_counts
    )
    assert last["state_prior_counts_after"][0][2] > model.sequence_initial_counts[2]


def test_spm_erp_uses_reflected_edges_even_for_short_sequences():
    firing = np.asarray([[0.6, 0.4], [0.5, 0.5], [0.2, 0.8]])
    log_activity = np.log(firing + 1 / 32)

    def smooth(fwhm):
        sigma = fwhm / np.sqrt(8 * np.log(2)) + np.finfo(float).eps
        radius = min(int(6 * sigma), len(firing))
        weights = np.exp(-(np.arange(-radius, radius + 1) ** 2) / (2 * sigma**2))
        padded = np.pad(log_activity, ((radius, radius), (0, 0)), mode="symmetric")
        return np.asarray(
            [np.convolve(column, weights / weights.sum(), mode="valid") for column in padded.T]
        ).T

    np.testing.assert_allclose(filtered_log_activity(firing), smooth(2) - smooth(16), atol=1e-14)
