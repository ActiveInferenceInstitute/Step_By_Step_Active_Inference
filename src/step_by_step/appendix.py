"""Hand-checkable probability and single-sweep exercises from the appendices."""

from __future__ import annotations

import numpy as np
from scipy.special import softmax

from .gnn_models import hand_calc_log_epsilon, load_model, observed_outcomes, stochastic
from .inference import bayes_update, exact_hmm

STATIC = {
    "appendix-static-example": "appendix_static_example",
    "appendix-static-exercise": "appendix_static_exercise",
}
DYNAMIC = {
    "appendix-hmm-example": "appendix_hmm_example",
    "appendix-hmm-exercise": "message_passing",
}


def rain_probabilities() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return likelihood, joint, and posterior tables in rain × cloud order."""
    model = load_model("rain_probability")
    cloud = stochastic(model, "D", (2,))
    likelihood = stochastic(model, "A", (2, 2))
    joint = likelihood * cloud
    return likelihood, joint, joint / joint.sum(axis=1, keepdims=True)


def marginal_message_sweeps(
    prior,
    likelihood,
    transition,
    observations,
    *,
    log_epsilon,
    iterations=1,
    protocol="appendix",
):
    """Run the hand exercise or one of the companion message-passing examples."""
    n_epochs = len(observations)
    beliefs = np.full((n_epochs, len(prior)), 1 / len(prior))
    if protocol == "appendix":
        backward = transition.T / transition.T.sum(axis=0)
    else:
        backward = transition.T
    observation_times = (n_epochs - 1,) if protocol == "all-observed" else range(n_epochs)
    rows = []
    for t in observation_times:
        for iteration in range(1, iterations + 1):
            for tau in range(n_epochs):
                observed = likelihood[observations[tau]] if tau <= t else np.zeros(len(prior))
                past = prior if tau == 0 else transition @ beliefs[tau - 1]
                future = backward @ beliefs[tau + 1] if tau + 1 < n_epochs else None
                past_message = 0.5 * np.log(past + log_epsilon)
                future_message = (
                    0.5 * np.log(future + log_epsilon)
                    if future is not None
                    else np.zeros_like(prior)
                )
                observation_message = np.log(observed + log_epsilon)
                target = past_message + future_message + observation_message
                record = {
                    "t": t + 1,
                    "tau": tau + 1,
                    "iteration": iteration,
                    "log_past": past_message.tolist(),
                    "log_future": future_message.tolist(),
                    "log_observation": observation_message.tolist(),
                }
                if protocol == "sequential":
                    # The companion indexes the initial depolarization by
                    # observation time t, then writes the update at state time tau.
                    initial = np.log(beliefs[t] + log_epsilon)
                    error = target - initial
                    target = initial + error
                    record["prediction_error"] = error.tolist()
                beliefs[tau] = softmax(target)
                record["posterior"] = beliefs[tau].tolist()
                rows.append(record)
    return rows


def one_sweep_per_observation(prior, likelihood, transition, observations, *, log_epsilon):
    """Appendix B's sequential two-epoch MMP, with its hand-calculation log offset."""
    return marginal_message_sweeps(
        prior, likelihood, transition, observations, log_epsilon=log_epsilon
    )


def _static_result(name: str, *, script_offset: bool = False) -> dict:
    model = load_model(name)
    prior = stochastic(model, "D", (2,))
    likelihood = stochastic(model, "A", (2, 2))[observed_outcomes(model)[0]]
    posterior, evidence = bayes_update(prior, likelihood)
    log_epsilon = hand_calc_log_epsilon(model) if script_offset else None
    if log_epsilon is not None:
        posterior = softmax(np.log(prior + log_epsilon) + np.log(likelihood + log_epsilon))
    rows = [
        {
            "state": index + 1,
            "prior": float(prior[index]),
            "evidence": evidence,
            "likelihood": float(likelihood[index]),
            "posterior": float(probability),
            **({"script_log_offset": log_epsilon} if log_epsilon is not None else {}),
        }
        for index, probability in enumerate(posterior)
    ]
    return {"trace": rows, "summary": rows, "gnn_source": [f"models/{name}.md"]}


def appendix_static_script() -> dict:
    """Run the original script's additive-log variant of the static exercise."""
    return _static_result(STATIC["appendix-static-exercise"], script_offset=True)


def run_appendix(scenario: str) -> dict:
    if scenario in STATIC:
        return _static_result(STATIC[scenario])
    name = DYNAMIC[scenario]
    model = load_model(name)
    observations = observed_outcomes(model)
    prior = stochastic(model, "D", (2,))
    likelihood = stochastic(model, "A", (2, 2))
    transition = stochastic(model, "B", (2, 2))
    filtered, smoothed, log_evidence = exact_hmm(prior, transition, likelihood[list(observations)])
    rows = one_sweep_per_observation(
        prior, likelihood, transition, observations, log_epsilon=hand_calc_log_epsilon(model)
    )
    summary = [
        {
            "tau": index + 1,
            "filtered": filtered[index].tolist(),
            "smoothed": smoothed[index].tolist(),
            "single_sweep": rows[index + len(observations)]["posterior"],
            "log_evidence": log_evidence,
        }
        for index in range(len(observations))
    ]
    return {"trace": rows, "summary": summary, "gnn_source": [f"models/{name}.md"]}
