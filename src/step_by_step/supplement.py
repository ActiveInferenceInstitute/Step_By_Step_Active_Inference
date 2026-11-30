"""Small runnable numerical examples from the publication-era supplement."""

import numpy as np
from scipy.special import softmax

from .appendix import appendix_static_script, marginal_message_sweeps, rain_probabilities
from .gnn_models import load_model, observed_outcomes, stochastic, tensor
from .inference import entropy, kl_divergence, likelihood_novelty, normalize, precision_updates


def novelty() -> dict:
    name = "dirichlet_novelty"
    model = load_model(name)
    prior = stochastic(model, "D", (2,))
    base_a = tensor(model, "a", (2, 2))
    belief = stochastic(model, "A", (2, 2)) @ prior
    rows = []
    for multiplier in (1, 10, 100):
        concentrations = multiplier * base_a
        rows.append(
            {
                "concentration_multiplier": multiplier,
                "concentrations": concentrations.tolist(),
                "outcome_prediction": belief.tolist(),
                "parameter_information": likelihood_novelty(concentrations, prior),
            }
        )
    return {"trace": rows, "summary": rows, "gnn_source": [f"models/{name}.md"]}


def prediction_error() -> dict:
    name = "three_epoch_prediction"
    model = load_model(name)
    prior = stochastic(model, "D", (2,))
    likelihood = stochastic(model, "A", (2, 2))[observed_outcomes(model, epochs=1)[0]]
    incoming = stochastic(model, "B_past", (2, 2)) @ prior
    reverse = stochastic(model, "B_future", (2, 2)).T
    rows = []
    for method, transition in (
        ("normalized-transpose", normalize(reverse)),
        ("supplement-softmax-transpose", softmax(reverse, axis=0)),
    ):
        outgoing = transition @ prior
        target = (np.log(incoming) + np.log(outgoing)) / 2 + np.log(likelihood)
        error = target - np.log(prior)
        rows.append(
            {
                "method": method,
                "tau": 2,
                "iteration": 1,
                "forward_message": incoming.tolist(),
                "backward_message": outgoing.tolist(),
                "prediction_error": error.tolist(),
                "depolarization": target.tolist(),
                "posterior": softmax(target).tolist(),
            }
        )
    return {"trace": rows, "summary": rows, "gnn_source": [f"models/{name}.md"]}


def paper_hint_precision() -> dict:
    """Use the published rounded five-policy scores to check the first update."""
    name = "paper_hint_precision"
    model = load_model(name)
    result = precision_updates(
        tensor(model, "E", (5,)),
        tensor(model, "G", (5,)),
        tensor(model, "F", (5,)),
        beta=float(tensor(model, "beta", (1,))[0]),
        beta_prior=float(tensor(model, "beta_prior", (1,))[0]),
        psi=float(tensor(model, "psi", (1,))[0]),
    )
    rows = [
        {
            "iteration": i + 1,
            "policy_prior": result["policy_prior"][i].tolist(),
            "policy_posterior": result["policy_posterior"][i].tolist(),
            "efe_prediction_error": float(error),
            "beta_after": float(result["beta"][i + 1]),
            "gamma_after": float(result["gamma"][i + 1]),
        }
        for i, error in enumerate(result["g_error"])
    ]
    return {"trace": rows, "summary": rows[:1], "gnn_source": [f"models/{name}.md"]}


def rain_example() -> dict:
    """Appendix A joint and conditional probabilities from native GNN A and D."""
    likelihood, joint, posterior = rain_probabilities()
    rows = [
        {
            "outcome": outcome,
            "likelihood_cloudy_clear": likelihood[i].tolist(),
            "joint_cloudy_clear": joint[i].tolist(),
            "marginal": float(joint[i].sum()),
            "posterior_cloudy_clear": posterior[i].tolist(),
        }
        for i, outcome in enumerate(("rain", "dry"))
    ]
    return {"trace": rows, "summary": rows, "gnn_source": ["models/rain_probability.md"]}


def policy_costs() -> dict:
    """Score the separate two-policy risk and ambiguity examples in Section 2.4."""
    name = "paper_policy_costs"
    model = load_model(name)
    preference = stochastic(model, "P_risk", (2,))
    log_offset = float(tensor(model, "LogPreferenceOffset", (1,))[0])
    if not np.log(np.finfo(float).tiny) <= log_offset < 0:
        raise ValueError("LogPreferenceOffset must give a positive finite offset below 1")
    epsilon = float(np.exp(log_offset))
    offset_preference = preference + epsilon
    risk_state = stochastic(model, "S_risk", (2, 2))
    risk_outcomes = stochastic(model, "A_risk", (2, 2)) @ risk_state
    ambiguity_state = stochastic(model, "S_ambiguity", (2, 2))
    ambiguity_likelihood = stochastic(model, "A_ambiguity", (2, 2))
    likelihood_entropy = entropy(ambiguity_likelihood)
    ambiguity_outcomes = ambiguity_likelihood @ ambiguity_state
    rows = [
        {
            "policy": index + 1,
            "risk_state_prediction": risk_state[:, index].tolist(),
            "risk_outcome_prediction": risk_outcomes[:, index].tolist(),
            "risk_preference_probability": preference.tolist(),
            "risk_preference_epsilon": epsilon,
            "risk": kl_divergence(risk_outcomes[:, index], offset_preference),
            "ambiguity_state_prediction": ambiguity_state[:, index].tolist(),
            "ambiguity_outcome_prediction": ambiguity_outcomes[:, index].tolist(),
            "ambiguity_likelihood_entropy": likelihood_entropy.tolist(),
            "ambiguity": float(likelihood_entropy @ ambiguity_state[:, index]),
        }
        for index in range(2)
    ]
    return {"trace": rows, "summary": rows, "gnn_source": [f"models/{name}.md"]}


def message_passing_script() -> dict:
    """Replay both original Message_passing_example.m observation schedules."""
    name = "message_passing"
    model = load_model(name)
    prior = stochastic(model, "D", (2,))
    likelihood = stochastic(model, "A", (2, 2))
    transition = stochastic(model, "B", (2, 2))
    observations = observed_outcomes(model)
    offset = float(tensor(model, "ScriptMMPLogEpsilon", (1,))[0])
    iteration_count = float(tensor(model, "ScriptMMPIterations", (1,))[0])
    if not 0 < offset < 1 or not iteration_count.is_integer() or iteration_count < 1:
        raise ValueError("The script requires a positive log offset and whole number of sweeps")
    iterations = int(iteration_count)
    rows = [
        {"protocol": protocol, **row}
        for protocol in ("all-observed", "sequential")
        for row in marginal_message_sweeps(
            prior,
            likelihood,
            transition,
            observations,
            log_epsilon=offset,
            iterations=iterations,
            protocol=protocol,
        )
    ]
    summary = [
        {key: row[key] for key in ("protocol", "t", "tau", "iteration", "posterior")}
        for row in rows
        if row["iteration"] == iterations
    ]
    return {
        "trace": rows,
        "summary": summary,
        "gnn_source": [f"models/{name}.md"],
        "inference_mode": "publication-era-script",
    }


SUPPLEMENT = {
    "appendix-rain": rain_example,
    "appendix-static-script": appendix_static_script,
    "message-passing-script": message_passing_script,
    "novelty": novelty,
    "prediction-error": prediction_error,
    "policy-costs": policy_costs,
    "policy-precision-hint": paper_hint_precision,
}
