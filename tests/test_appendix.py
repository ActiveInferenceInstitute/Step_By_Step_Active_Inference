import numpy as np

from step_by_step.appendix import rain_probabilities, run_appendix
from step_by_step.plots_concepts import free_energy_curve


def test_appendix_rain_joint_and_posteriors():
    likelihood, joint, posterior = rain_probabilities()
    np.testing.assert_allclose(likelihood.sum(axis=0), 1)
    np.testing.assert_allclose(joint, [[0.42, 0.003], [0.28, 0.297]])
    np.testing.assert_allclose(joint.sum(axis=1), [0.423, 0.577])
    np.testing.assert_allclose(posterior[:, 0], [0.42 / 0.423, 0.28 / 0.577])


def test_appendix_static_matches_hand_calculation():
    example = run_appendix("appendix-static-example")["trace"]
    exercise = run_appendix("appendix-static-exercise")["trace"]
    np.testing.assert_allclose([item["posterior"] for item in example], [0.75, 0.25])
    np.testing.assert_allclose([item["posterior"] for item in exercise], [12 / 13, 1 / 13])


def test_appendix_sequential_sweeps_match_rounded_paper_values():
    cases = {
        "appendix-hmm-example": [0.8683, 0.2865, 0.9115, 0.0781],
        "appendix-hmm-exercise": [0.8922, 0.7345, 0.9315, 0.9663],
    }
    for scenario, expected in cases.items():
        trace = run_appendix(scenario)["trace"]
        assert [(row["t"], row["tau"]) for row in trace] == [(1, 1), (1, 2), (2, 1), (2, 2)]
        np.testing.assert_allclose(
            [row["posterior"][0] for row in trace], expected, rtol=0, atol=0.00005
        )


def test_free_energy_curve_attains_negative_log_evidence():
    values = free_energy_curve([0.5, 0.6, 0.7, 0.8, 0.9])
    np.testing.assert_allclose(values[3], np.log(2), rtol=0, atol=1e-12)
    assert np.argmin(values) == 3
