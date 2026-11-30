import numpy as np
import pytest

from step_by_step.gnn_models import (
    load_auditory_models,
    load_explore_model,
    load_model,
    load_precision_model,
    stochastic,
    tensor,
)

MODELS = (
    "perception",
    "perception_figure3",
    "message_passing",
    "explore_exploit",
    "auditory_tone",
    "auditory_hierarchy",
    "policy_precision",
)


@pytest.mark.parametrize("name", MODELS)
def test_gnn_extracts_declared_model(name):
    model = load_model(name)
    assert model.model_name
    assert model.initial_parameterization
    assert model.connections
    assert model.equations


def test_explore_likelihoods_transitions_and_control_axes():
    model = load_explore_model()
    hint, reward, behavior = model.likelihoods
    assert hint.shape == reward.shape == (3, 2, 4)
    assert behavior.shape == (4, 2, 4)
    assert hint[1, 0, 1] == hint[2, 1, 1] == 1
    np.testing.assert_allclose(reward[2, :, 2], [0.8, 0.2])
    np.testing.assert_allclose(reward[2, :, 3], [0.2, 0.8])
    np.testing.assert_array_equal(
        model.behavior_transition.argmax(axis=0), np.tile(range(4), (4, 1))
    )
    np.testing.assert_array_equal(model.policy_controls[:, :, 0], np.zeros((2, 5)))
    np.testing.assert_array_equal(model.policies, [[0, 1, 1, 2, 3], [0, 2, 3, 0, 0]])
    for process, agent in zip(model.process_likelihoods, model.likelihoods, strict=True):
        np.testing.assert_array_equal(process, agent)
    np.testing.assert_array_equal(model.process_context_transition, model.context_transition)
    np.testing.assert_array_equal(model.process_behavior_transition, model.behavior_transition)
    with pytest.raises(ValueError, match="read-only"):
        model.policies[0, 0] = 1


def test_explore_process_priors_and_author_sim_options():
    model = load_explore_model()
    np.testing.assert_array_equal(model.context_prior, [0.5, 0.5])
    np.testing.assert_array_equal(model.initial_counts, [0.25, 0.25])
    np.testing.assert_array_equal(model.process_context_prior, [1, 0])
    np.testing.assert_array_equal(model.process_context_prior_reversed, [0, 1])
    np.testing.assert_array_equal(model.process_behavior_prior, [1, 0, 0, 0])
    assert [(case.trials, case.reversal_after) for case in model.scenarios.values()] == [
        (1, 0),
        (30, 0),
        (32, 4),
        (32, 4),
        (32, 4),
    ]
    assert not model.scenarios[3].uses_reversed_context(3)
    assert model.scenarios[3].uses_reversed_context(4)
    assert not model.scenarios[2].uses_reversed_context(29)
    assert (model.alpha, model.beta, model.eta, model.omega) == (32, 1, 0.5, 1)
    assert (model.tau, model.erp, model.zeta, model.iterations, model.log_epsilon) == (
        12,
        1,
        3,
        16,
        1e-16,
    )


def test_explore_time_preferences_fig8_observations_and_fit_controls():
    model = load_explore_model()
    assert [value.shape for value in model.preferences] == [(3, 3), (3, 3), (4, 3)]
    hint, high_risk_feedback, behavior = model.preferences_for(model.risk_single[1])
    assert not hint.any()
    assert not behavior.any()
    np.testing.assert_array_equal(high_risk_feedback, [[0, 0, 0], [0, -1, -1], [0, 8, 4]])
    assert model.figure8_trial(0)["actions"] == [1, 2]
    assert model.figure8_trial(0)["outcomes"] == [0, 1]
    assert model.figure8_trial(1)["actions"] == [3, 0]
    assert model.figure8_trial(1)["outcomes"] == [0, 0]
    np.testing.assert_array_equal(model.fit_prior_natural, [16, 5, 0.5])
    np.testing.assert_array_equal(model.fit_truth, [4, 6, 0.5])
    np.testing.assert_array_equal(model.fit_alpha, [4, 16, 24])
    np.testing.assert_array_equal(model.fit_risk, [4, 6])
    np.testing.assert_array_equal(model.fit_eta, [0.2, 0.8])


def test_hierarchy_joint_likelihood_feedback_and_report_control():
    model = load_auditory_models()
    tones = stochastic(load_model("auditory_hierarchy"), "A_tone", (2, 4, 6, 3))
    for report in range(3):
        np.testing.assert_array_equal(tones[..., report], model.sequence_tone_process)
    np.testing.assert_array_equal(
        model.sequence_tone_process[:, 2].argmax(axis=0), [0, 0, 0, 1, 0, 0]
    )
    np.testing.assert_array_equal(model.sequence_feedback[:, :, 5, 1].argmax(axis=0), [2, 2, 1, 1])
    np.testing.assert_array_equal(model.sequence_feedback[:, :, 5, 2].argmax(axis=0), [1, 1, 2, 2])
    assert not model.policy_controls[:-1].any()
    np.testing.assert_array_equal(model.policy_controls[-1, :, 2], [1, 2])
    np.testing.assert_array_equal(model.feedback_preference[:, 5], [0, -1, 1])
    assert not model.feedback_preference[:, :5].any()
    assert not model.tone_preference.any()


def test_hierarchy_literal_and_intended_prior_roles():
    model = load_auditory_models()
    np.testing.assert_array_equal(model.tone_link, np.eye(2))
    np.testing.assert_array_equal(model.tone_process_likelihood, np.eye(2))
    np.testing.assert_array_equal(model.tone_initial_counts, [1, 1])
    np.testing.assert_array_equal(model.sequence_initial_counts, [1, 1, 1, 1])
    np.testing.assert_array_equal(model.phase_initial_counts, [100, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(model.report_initial_counts, [100, 0, 0])
    np.testing.assert_array_equal(
        model.script_sequence_tone_likelihood, model.sequence_tone_process
    )
    assert (model.sequence_tone_likelihood > 0).all()
    np.testing.assert_allclose(model.tone_likelihood_counts.sum(axis=0), 100)
    np.testing.assert_allclose(model.sequence_tone_likelihood_counts.sum(axis=0), 100)
    np.testing.assert_array_equal(model.schedules["standard"], [2] * 10)
    np.testing.assert_array_equal(model.schedules["deviant"], [2] * 9 + [0])
    np.testing.assert_array_equal(model.schedules["control"], [0] * 10)
    assert (model.horizon, model.alpha, model.tau, model.iterations) == (6, 512, 4, 16)


def test_printed_policy_precision_inputs_come_from_gnn():
    model = load_precision_model()
    np.testing.assert_array_equal(model.uniform_prior, [0.5, 0.5])
    np.testing.assert_array_equal(model.efe["agreement"], [10, 9])
    np.testing.assert_array_equal(model.efe["disagreement"], [1, 9])
    np.testing.assert_array_equal(model.vfe, [20, 1])
    assert (model.beta, model.psi, model.iterations) == (1, 2, 16)


def test_bindings_refuse_incorrect_axis_order():
    model = load_model("explore_exploit")
    with pytest.raises(ValueError, match=r"expected finite"):
        tensor(model, "A_reward", (2, 3, 4))
