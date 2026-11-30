import numpy as np
import pytest

from step_by_step.gnn_models import load_explore_model
from step_by_step.inference import SPMCategoricalSampler
from step_by_step.simulations import simulate_explore


def test_publication_solver_figure_8_witness():
    model = load_explore_model()
    result = simulate_explore(
        20220204,
        rs=float(model.risk_single[0]),
        forced_trials=[model.figure8_trial(0)],
        inference_mode="spm-publication",
    )
    after_hint, after_payoff = result["trace"]
    # Publication-era solver at 20a3c064 with SPM12 r7771, run in GNU Octave.
    np.testing.assert_allclose(
        after_hint["post_observation_efe"],
        [
            10.091990412898681,
            8.691990482616877,
            10.491990482454998,
            10.091990204300720,
            10.091990412898681,
        ],
        atol=1e-11,
        rtol=0,
    )
    np.testing.assert_allclose(
        after_payoff["variational_free_energy"],
        [0, 1.9560114993178346, 24.980545275596892, 0, 0],
        atol=1e-11,
        rtol=0,
    )
    assert after_hint["precision"][-1] == pytest.approx(1.4946021162659013, abs=1e-11)
    assert after_payoff["precision"][-1] == pytest.approx(1.2200663462478067, abs=1e-11)
    assert result["random_draws_used"] == 0


def test_sampling_consumes_draws_for_deterministic_probabilities():
    sampler = SPMCategoricalSampler(20220204, [0.9, 0.2])
    assert sampler.sample([1, 0]) == 0
    assert sampler.sample([0.2, 0.8]) == 1
    assert sampler.consumed == 2
    with pytest.raises(ValueError, match="tape ended"):
        sampler.sample([1, 0])


def test_postfit_replay_fixes_observations_and_actions_but_draws_hidden_states():
    model = load_explore_model()
    path = model.figure8_trial(0)
    shared = {"n_trials": 1, "rs": model.risk_single[0], "inference_mode": "spm-publication"}
    forced = simulate_explore(7, forced_trials=[path], **shared)
    replay = simulate_explore(
        7,
        observed_trials=[path["observations"]],
        observed_actions=[path["actions"]],
        random_draws=[0.9] * 6,
        **shared,
    )
    assert replay["random_draws_used"] == 6
    assert replay["trials"] == forced["trials"]
