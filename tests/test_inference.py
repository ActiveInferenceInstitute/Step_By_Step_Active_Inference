import numpy as np
import pytest

from step_by_step.inference import (
    dirichlet_update,
    efe_components,
    factorized_efe,
    factorized_mmp,
    likelihood_novelty,
)
from step_by_step.simulations import replay_explore, run_scenario, simulate_explore


def test_paper_perception_and_vfe_minimum():
    result = run_scenario("perception", 0)
    assert result["evidence"] == pytest.approx(0.46)
    np.testing.assert_allclose(result["posterior"], [0.405 / 0.46, 0.055 / 0.46])
    result = run_scenario("perception-figure3", 0)
    assert result["evidence"] == 0.5
    np.testing.assert_allclose(result["posterior"], [0.8, 0.2])
    smallest = int(np.argmin(result["free_energy"]))
    assert abs(result["q_grid"][smallest] - 0.8) < 0.01
    assert result["free_energy"][smallest] == pytest.approx(-np.log(0.5), abs=1e-5)


def test_dynamic_exact_smoothing_and_marginal_messages():
    result = run_scenario("hmm", 0)
    np.testing.assert_allclose(result["filtered"][:, 0], [0.9, 0.81 / 0.82])
    np.testing.assert_allclose(result["smoothed"][:, 0], [0.81 / 0.82, 0.81 / 0.82])
    mmp = result["marginal"]["posterior"]
    np.testing.assert_allclose(mmp[1, 0], [0.9, 0.1])
    np.testing.assert_allclose(mmp[-1], result["smoothed"], atol=1e-9)
    assert result["variational"]["posterior"][-1, 0, 0] > mmp[-1, 0, 0]


def test_precision_sign_and_figure8_teaching_paths():
    cases = run_scenario("precision", 0)["cases"]
    assert cases["agreement"]["gamma"][-1] == pytest.approx(1.27846, abs=1e-5)
    assert cases["disagreement"]["gamma"][-1] == pytest.approx(0.14178, abs=1e-5)
    averse = run_scenario("explore-averse", 0)
    seeking = run_scenario("explore-seeking", 0)
    assert averse["trials"][0]["actions"] == [1, 2]
    assert seeking["trials"][0]["actions"] == [3, 0]
    assert averse["trace"][0]["precision"][-1] > 1
    assert seeking["trace"][0]["precision"][-1] < 1
    assert averse["trace"][1]["precision"][0] == averse["trace"][0]["precision"][-1]


def test_efe_decomposition_and_parameter_novelty():
    likelihood = np.array([[0.25, 0.5], [0.75, 0.5]])
    prior = np.array([0.9, 0.1])
    values = efe_components(prior, likelihood, np.array([0.8, 0.2]))
    assert values["expected_free_energy"] == pytest.approx(
        -values["expected_log_preference"] - values["information_gain"]
    )
    concentrations = np.array([[0.25, 1], [0.75, 1]])
    assert likelihood_novelty(concentrations, prior) == pytest.approx(0.505)
    assert likelihood_novelty(100 * concentrations, prior) == pytest.approx(0.00505)
    np.testing.assert_allclose(
        dirichlet_update(np.array([50, 50]), np.array([0, 1]), 1, 0.1), [5, 6]
    )


def test_adaptive_replay_agrees_and_handles_extreme_precision():
    settings = {"alpha": 4, "rs": 6, "eta": 0.5}
    result = simulate_explore(27, n_trials=32, reversal=True, **settings)
    trials = result["trials"]
    received = replay_explore(trials, return_probabilities=True, **settings)
    np.testing.assert_allclose(received, [trial["probabilities"] for trial in trials], atol=1e-12)
    expected_logp = sum(sum(trial["log_probabilities"]) for trial in trials)
    assert replay_explore(trials, **settings) == pytest.approx(expected_logp)
    assert np.isfinite(replay_explore(trials, alpha=5000, rs=6, eta=0.5))
    assert [trial["context"] for trial in trials] == [0] * 4 + [1] * 28
    assert trials == simulate_explore(27, n_trials=32, reversal=True, **settings)["trials"]


def test_hierarchical_expected_and_unexpected_fourth_tone():
    standard = run_scenario("auditory-standard", 27)
    deviant = run_scenario("auditory-deviant", 27)
    assert standard["summary"][:-1] == deviant["summary"][:-1]
    assert standard["summary"][-1]["report"] == 2
    assert deviant["summary"][-1]["report"] == 1
    assert standard["inference_mode"] == "hierarchical-mmp-script-fields"
    assert standard["summary"][-1]["sequence_surprise_at_4"] < 0.3
    assert deviant["summary"][-1]["sequence_surprise_at_4"] > 1.5
    trial = deviant["trials"][-1]
    low_peak, high_peak = [
        timeline[np.argmax(abs(erp))]
        for timeline, erp in zip(trial["phase_samples"], trial["phase_erp"])
    ]
    assert low_peak < high_peak


def test_factorized_mmp_posterior_uses_declared_terminal_weight():
    prior = (np.array([0.9, 0.1]),)
    no_transitions = (np.empty((1, 0, 2, 2)),)
    uninformative = (np.full((2, 2), 0.5),)
    kwargs = {"iterations": 3, "tau": 1}
    script = factorized_mmp(prior, no_transitions, uninformative, [(0,)], **kwargs)
    table = factorized_mmp(
        prior, no_transitions, uninformative, [(0,)], terminal="table-2", **kwargs
    )
    np.testing.assert_allclose(script["beliefs"][0][0, 0], [0.9, 0.1])
    np.testing.assert_allclose(table["beliefs"][0][0, 0], [0.75, 0.25])
    assert script["iterations"][0].shape == (4, 1, 1, 2)


def test_factorized_efe_counts_redundant_modalities_as_joint_information():
    beliefs = (np.array([[[0.5, 0.5]]]),)
    visible = np.eye(2)
    score = factorized_efe(beliefs, (visible, visible), (np.zeros((2, 1)),) * 2, start=0)
    assert score["information_gain"][0] == pytest.approx(np.log(2))
    assert score["risk"][0] == pytest.approx(np.log(2))
    assert score["ambiguity"][0] == pytest.approx(0.0)
    assert score["expected_free_energy"][0] == pytest.approx(np.log(2))


def test_figure8_policy_conditioned_traces_and_printed_supported_cost():
    result = run_scenario("explore-averse", 1)
    initial, after_hint = result["initial_inference"][0], result["trace"][0]
    assert result["inference_mode"] == "spm-publication"
    assert np.shape(initial["state_iterations"]["context"]) == (17, 5, 3, 2)
    assert np.shape(after_hint["state_prediction_errors"]["behavior"]) == (16, 5, 3, 4)
    assert np.shape(after_hint["policy_iterations"]) == (16, 5)
    assert int(np.argmin(after_hint["post_observation_efe"])) == 1
    assert after_hint["variational_free_energy"][1:3] == pytest.approx([1.7321, 1.7321], abs=0.002)
    np.testing.assert_allclose(np.sum(after_hint["state_beliefs"]["context"], axis=1), 1)
    trial = result["trials"][0]
    replay = {key: trial[key] for key in ("actions", "outcomes", "observations")}
    inferred = replay_explore([replay], return_probabilities=True, inference_mode="spm-publication")
    np.testing.assert_allclose(inferred, [trial["probabilities"]], atol=1e-12)


def test_bound_learning_and_auditory_schedules():
    stable = run_scenario("learning-rs3", 20220204)
    reversed_case = run_scenario("reversal", 20220204)
    assert all(trial["context"] == 0 for trial in stable["trials"])
    assert stable["summary"][-1]["p_left_prior"] > 0.8
    assert [row["context"] for row in reversed_case["trials"]] == [0] * 4 + [1] * 28
    assert reversed_case["summary"][-1]["p_left_prior"] < 0.3
    literal = run_scenario("auditory-standard", 27)
    intended = run_scenario("auditory-standard-intended", 27)
    assert intended["inference_mode"] == "hierarchical-mmp-intended-fields"
    assert intended["summary"][-1]["correct"] and literal["summary"][-1]["correct"]
    assert intended["trace"][3]["p_high_prior"] != pytest.approx(
        literal["trace"][3]["p_high_prior"]
    )
    assert np.shape(literal["trials"][-1]["lower_firing"]) == (192, 2)
    assert np.shape(literal["trials"][-1]["upper_firing"]) == (192, 4)
