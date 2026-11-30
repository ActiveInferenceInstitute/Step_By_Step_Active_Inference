"""Reproducible experiments driven by the tutorial's authored GNN models."""

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import log_softmax, logsumexp, softmax

from .factorized_trials import run_explore_mmp
from .gnn_models import (
    ExplorationModel,
    load_auditory_models,
    load_explore_model,
    load_model,
    load_precision_model,
    observed_outcomes,
    stochastic,
)
from .hierarchy import run_auditory_mmp
from .inference import (
    bayes_update,
    dirichlet_update,
    entropy,
    exact_hmm,
    kl_divergence,
    message_passing,
    normalize,
    precision_updates,
    variational_free_energy,
)
from .reference import reference_uniforms

SCENARIOS = (
    "perception",
    "perception-figure3",
    "perception-figure5",
    "hmm",
    "precision",
    "habitual",
    "explore-averse",
    "explore-seeking",
    "learning",
    "learning-rs3",
    "reversal",
    "reversal-rs3",
    "auditory-standard",
    "auditory-deviant",
    "auditory-control",
    "auditory-standard-intended",
    "auditory-deviant-intended",
)
ACTIONS = ("start", "hint", "left", "right")

EXPLORE_TRIALS = {"explore-averse", "explore-seeking"}
EXPLORE_LEARNING = {"learning", "learning-rs3", "reversal", "reversal-rs3"}
MODEL_OVERRIDES = {
    **dict.fromkeys(EXPLORE_TRIALS | EXPLORE_LEARNING, "explore_exploit"),
    "perception": "perception",
    "perception-figure3": "perception_figure3",
    "perception-figure5": "perception_figure5",
    "hmm": "message_passing",
    "precision": "policy_precision",
    "habitual": "policy_precision",
}


def override_source(scenario: str, role: str | None) -> str:
    if scenario.startswith("auditory-") and scenario in SCENARIOS:
        if role not in {"upper", "lower"}:
            raise ValueError("Choose --model-role upper or lower for an auditory scenario")
        return {"upper": "auditory_hierarchy", "lower": "auditory_tone"}[role]
    if role is not None:
        raise ValueError("--model-role applies to auditory scenarios")
    if scenario not in MODEL_OVERRIDES:
        raise ValueError(f"Scenario {scenario!r} does not accept a model override")
    return MODEL_OVERRIDES[scenario]


def _perception(name: str, path: Path | None = None) -> dict:
    model = load_model(name, path)
    prior = stochastic(model, "D", (2,))
    likelihood = stochastic(model, "A", (2, 2))
    outcome = int(observed_outcomes(model)[0])
    posterior, evidence = bayes_update(prior, likelihood[outcome])
    q_grid = np.linspace(0.001, 0.999, 101)
    free_energy = np.asarray(
        [variational_free_energy(np.array([q, 1 - q]), prior, likelihood[outcome]) for q in q_grid]
    )
    labels = ("concave", "convex") if name == "perception" else ("state 1", "state 2")
    rows = [
        {
            "state": state,
            "prior": float(prior[i]),
            "likelihood": float(likelihood[outcome, i]),
            "posterior": float(posterior[i]),
            "evidence": evidence,
        }
        for i, state in enumerate(labels)
    ]
    return {
        "trace": rows,
        "summary": rows,
        "prior": prior,
        "likelihood": likelihood[outcome],
        "likelihood_matrix": likelihood,
        "observed_outcome": outcome,
        "posterior": posterior,
        "evidence": evidence,
        "q_grid": q_grid,
        "free_energy": free_energy,
        "gnn_source": [f"models/{name}.md"],
    }


def _hmm(path: Path | None = None) -> dict:
    model = load_model("message_passing", path)
    prior = stochastic(model, "D", (2,))
    transition = stochastic(model, "B", (2, 2))
    observations = stochastic(model, "A", (2, 2))[observed_outcomes(model)]
    filtered, smoothed, log_evidence = exact_hmm(prior, transition, observations)
    traces = {}
    rows = []
    for method in ("marginal", "variational"):
        result = message_passing(prior, transition, observations, method=method, step_size=1)
        traces[method] = result
        for i, beliefs in enumerate(result["posterior"][1:]):
            for t, (first, second) in enumerate(beliefs):
                rows.append(
                    {
                        "method": method,
                        "iteration": i + 1,
                        "epoch": t + 1,
                        "q_state_1": float(first),
                        "q_state_2": float(second),
                        "forward_log_message": result["forward_log_message"][i, t].tolist(),
                        "backward_log_message": result["backward_log_message"][i, t].tolist(),
                        "state_error": result["prediction_error"][i, t].tolist(),
                    }
                )
    summary = [
        {
            "epoch": t + 1,
            "exact_filter_state_1": float(filtered[t, 0]),
            "exact_smoother_state_1": float(smoothed[t, 0]),
            "log_evidence": log_evidence,
            "mmp_state_1": float(traces["marginal"]["posterior"][-1, t, 0]),
            "vmp_state_1": float(traces["variational"]["posterior"][-1, t, 0]),
        }
        for t in range(len(filtered))
    ]
    return {
        "trace": rows,
        "summary": summary,
        "filtered": filtered,
        "smoothed": smoothed,
        **traces,
        "gnn_source": ["models/message_passing.md"],
    }


def _precision(habitual: bool = False, path: Path | None = None) -> dict:
    model = load_precision_model(path)
    weights = model.habit_prior if habitual else model.uniform_prior
    efe = dict(model.efe)
    vfe = model.vfe
    cases, trace, summary = {}, [], []
    for name, case_efe in efe.items():
        result = precision_updates(
            weights,
            case_efe,
            vfe,
            beta=model.beta,
            psi=model.psi,
            iterations=model.iterations,
        )
        cases[name] = result
        summary.append(
            {
                "case": name,
                "initial_gamma": float(result["gamma"][0]),
                "final_gamma": float(result["gamma"][-1]),
            }
        )
        for i, error in enumerate(result["g_error"]):
            trace.append(
                {
                    "case": name,
                    "iteration": i + 1,
                    "beta": float(result["beta"][i + 1]),
                    "gamma": float(result["gamma"][i + 1]),
                    "efe_prediction_error": float(error),
                    "prior_policy_1": float(result["policy_prior"][i, 0]),
                    "posterior_policy_1": float(result["policy_posterior"][i, 0]),
                }
            )
    return {
        "trace": trace,
        "summary": summary,
        "cases": cases,
        "efe": efe,
        "vfe": vfe,
        "gnn_source": ["models/policy_precision.md"],
    }


@lru_cache(maxsize=1)
def _explore_inputs() -> dict:
    model = load_explore_model()
    likelihoods = model.likelihoods
    policies = model.policies
    behavior_transition = model.behavior_transition
    context_transition = model.context_transition
    initial = int(model.behavior_prior.argmax())
    locations = np.empty_like(policies)
    for policy in range(policies.shape[1]):
        current = initial
        for t, action in enumerate(policies[:, policy]):
            current = int(behavior_transition[:, current, action].argmax())
            locations[t, policy] = current
    if (
        not np.array_equal(context_transition, np.eye(2))
        or not np.array_equal(model.process_context_transition, np.eye(2))
        or not np.array_equal(locations, policies)
        or not np.array_equal(behavior_transition, model.process_behavior_transition)
        or np.any(model.preferences[0])
        or np.any(model.preferences[2])
    ):
        raise ValueError(
            "explore replay requires static context and actions that identify visited locations"
        )
    return {
        "likelihoods": likelihoods,
        "process_likelihoods": model.process_likelihoods,
        "entropy": [entropy(item) for item in likelihoods],
        "policies": policies,
        "initial_counts": model.initial_counts,
        "environment_prior": model.process_context_prior,
        "reversed_prior": model.process_context_prior_reversed,
        "habit_prior": model.habit_prior,
        "preference": model.preferences[1],
        "win_basis": model.win_basis,
        "iterations": model.iterations,
        "psi": model.precision_step_divisor,
    }


def _explore_scores(context: np.ndarray, step: int, preferences: np.ndarray, inputs: dict) -> tuple:
    # Action fixes the observed behavior, so its entropy is zero.
    hint, reward, _ = inputs["likelihoods"]
    h_hint, h_reward, _ = inputs["entropy"]
    q_hint = context @ hint
    q_reward = context @ reward
    outcome_entropy = entropy(q_hint) + entropy(q_reward)
    conditional_entropy = context @ (h_hint + h_reward)
    future = inputs["policies"][step:]
    times = np.arange(len(future))[:, None]
    utility = preferences[:, step + 1 :].T @ q_reward
    policy_utility = utility[times, future].sum(axis=0)
    policy_ambiguity = conditional_entropy[future].sum(axis=0)
    policy_information = outcome_entropy[future].sum(axis=0) - policy_ambiguity
    # Each policy has the same horizon. Unweighted hint and behavior
    # preferences still contribute their log normalizers to the KL risk.
    normalizer = inputs["preference_normalizer"][step]
    policy_risk = normalizer - policy_utility - outcome_entropy[future].sum(axis=0)
    return (
        policy_risk + policy_ambiguity,
        policy_information,
        policy_utility,
        policy_risk,
        policy_ambiguity,
    )


def _action_distribution(
    context: np.ndarray,
    step: int,
    selected: list[int],
    preferences: np.ndarray,
    alpha: float,
    gamma: float,
    inputs: dict,
    prior_vfe: float,
) -> tuple[np.ndarray, np.ndarray, tuple, np.ndarray]:
    policies = inputs["policies"]
    eligible = np.ones(policies.shape[1], dtype=bool)
    for previous_step, action in enumerate(selected):
        eligible &= policies[previous_step] == action
    scores = _explore_scores(context, step, preferences, inputs)
    efe = scores[0]
    policy_logits = np.full(policies.shape[1], -np.inf)
    policy_logits[eligible] = (
        np.log(inputs["habit_prior"][eligible]) - prior_vfe - gamma * efe[eligible]
    )
    policy = softmax(policy_logits)
    action_logits = np.full(len(ACTIONS), -np.inf)
    np.logaddexp.at(action_logits, policies[step], policy_logits)
    log_probability = log_softmax(alpha * action_logits)
    return np.exp(log_probability), policy, scores, log_probability


def _epoch_precision(
    prior: np.ndarray,
    efe: np.ndarray,
    vfe: np.ndarray,
    beta_current: float,
    beta_prior: float,
    *,
    detailed: bool,
    iterations: int,
    psi: float,
) -> tuple[float, dict | None]:
    if detailed:
        trace = precision_updates(
            prior,
            efe,
            vfe,
            beta=beta_current,
            beta_prior=beta_prior,
            iterations=iterations,
            psi=psi,
        )
        return float(trace["beta"][-1]), trace
    first = np.log(prior)
    for _ in range(iterations):
        score = first - efe / beta_current
        before = np.exp(score - np.max(score))
        after = before * np.exp(-vfe)
        error = np.dot(after / after.sum() - before / before.sum(), -efe)
        beta_current = max(beta_current + (beta_prior - beta_current - error) / psi, 1e-4)
    return float(beta_current), None


def _observation_likelihood(action: int, outcome: int, inputs: dict) -> np.ndarray:
    hint, reward, _ = inputs["likelihoods"]
    if action == 0 and outcome == 0:
        return np.ones(2)
    if action in (1, 2, 3) and outcome in (0, 1):
        return (hint if action == 1 else reward)[outcome + 1, :, action]
    raise ValueError(f"invalid outcome {outcome} for action {action}")


def _explore_trials(
    *,
    rng: np.random.Generator | None,
    examples: list[dict] | None,
    n_trials: int,
    alpha: float,
    rs: float | None,
    eta: float,
    beta: float,
    omega: float,
    reversal: bool,
    detailed: bool,
    reversal_after: int | None = None,
) -> tuple[list[dict], list[dict], list[dict]]:
    if alpha <= 0 or beta <= 0 or not 0 <= eta <= 1 or not 0 < omega <= 1:
        raise ValueError("invalid explore–exploit parameters")
    inputs = _explore_inputs().copy()
    preferences = inputs["preference"].copy()
    if rs is not None:
        preferences[2] = rs * inputs["win_basis"]
    log_norm = logsumexp(preferences[:, 1:], axis=0) + np.log(3) + np.log(4)
    inputs["preference_normalizer"] = np.cumsum(log_norm[::-1])[::-1]
    counts = inputs["initial_counts"].copy()
    policy_table = inputs["policies"]
    switch = max(1, n_trials // 8) if reversal and reversal_after is None else reversal_after
    trials, rows, trial_summaries = [], [], []
    for trial in range(n_trials):
        context = normalize(counts)
        initial = context.copy()
        if examples is not None:
            example = examples[trial]
            environment = example.get("context", -1)
            if len(example["actions"]) != 2 or len(example["outcomes"]) != 2:
                raise ValueError("each trial must specify two actions and two outcomes")
        else:
            process_prior = inputs[
                "reversed_prior" if switch is not None and trial >= switch else "environment_prior"
            ]
            environment = (
                int(process_prior.argmax())
                if np.count_nonzero(process_prior) == 1
                else (int(rng.choice(len(process_prior), p=process_prior)))
            )
        selected, observed, probabilities, log_probabilities = [], [], [], []
        per_step = []
        beta_current = beta
        prior_vfe = 0.0
        for step in range(policy_table.shape[0]):
            action_p, policy_p, scores, action_logp = _action_distribution(
                context, step, selected, preferences, alpha, 1 / beta_current, inputs, prior_vfe
            )
            efe, information, utility, risk, ambiguity = scores
            if examples is None:
                action = int(rng.choice(len(ACTIONS), p=action_p))
                if action == 0:
                    outcome = 0
                else:
                    modality = 0 if action == 1 else 1
                    outcome = int(
                        rng.choice(
                            2, p=inputs["process_likelihoods"][modality][1:, environment, action]
                        )
                    )
            else:
                action = int(example["actions"][step])
                outcome = int(example["outcomes"][step])
            if not 0 <= action < len(ACTIONS) or not np.isfinite(action_logp[action]):
                raise ValueError(
                    f"action {action} is outside admissible policy paths at step {step + 1}"
                )
            likelihood = _observation_likelihood(action, outcome, inputs)
            old = context
            context, evidence = bayes_update(context, likelihood)
            selected.append(action)
            observed.append(outcome)
            probabilities.append(float(action_p[action]))
            log_probabilities.append(float(action_logp[action]))
            # An observed action has zero generative likelihood on paths
            # assigning another action. Use the same log floor as the
            # variational trace and enforce exact support on subsequent choices.
            mismatch = policy_table[step] != action
            prior_vfe += -float(np.log(evidence))
            vfe = np.where(mismatch, 16.0, prior_vfe)
            active = policy_p > 0
            if detailed or (step == 0 and action == 1):
                if step + 1 < policy_table.shape[0]:
                    post_observation_efe = _explore_scores(context, step + 1, preferences, inputs)[
                        0
                    ]
                else:
                    post_observation_efe = np.zeros_like(efe)
                beta_current, precision = _epoch_precision(
                    inputs["habit_prior"][active],
                    post_observation_efe[active],
                    vfe[active],
                    beta_current,
                    beta,
                    detailed=detailed,
                    iterations=inputs["iterations"],
                    psi=inputs["psi"],
                )
            if detailed:
                posterior = np.zeros(policy_p.shape)
                policy_prior = posterior.copy()
                posterior[active] = precision["policy_posterior"][-1]
                policy_prior[active] = precision["policy_prior"][-1]
                policy_energy = float(posterior @ vfe + kl_divergence(posterior, policy_prior))
                hint, reward, behavior = inputs["likelihoods"]
                forecast = [
                    (likelihood[:, :, action] @ old).tolist()
                    for likelihood in (hint, reward, behavior)
                ]
                row = {
                    "trial": trial + 1,
                    "step": step + 1,
                    "true_context": environment,
                    "action": ACTIONS[action],
                    "action_index": action,
                    "outcome_index": outcome,
                    "p_action": float(action_p[action]),
                    "outcome_probability": evidence,
                    "surprise": -float(np.log(evidence)),
                    "p_left_prior": float(old[0]),
                    "p_left_after": float(context[0]),
                    "policy_before_choice": policy_p.tolist(),
                    "policy_posterior": posterior.tolist(),
                    "policy_prior_after": policy_prior.tolist(),
                    "expected_free_energy": efe.tolist(),
                    "post_observation_efe": post_observation_efe.tolist(),
                    "information_gain": information.tolist(),
                    "utility": utility.tolist(),
                    "risk": risk.tolist(),
                    "ambiguity": ambiguity.tolist(),
                    "aggregate_free_energy": policy_energy,
                    "forecast_outcomes": forecast,
                    "state_average_after": context.tolist(),
                    "precision_iterations": len(precision["g_error"]),
                    "action_probabilities": action_p.tolist(),
                    "variational_free_energy": vfe.tolist(),
                    "precision": precision["gamma"].tolist(),
                    "efe_prediction_error": precision["g_error"].tolist(),
                }
                rows.append(row)
                per_step.append(row)
        counts = dirichlet_update(counts, context, eta, omega)
        trials.append(
            {
                "context": environment,
                "actions": selected,
                "outcomes": observed,
                "probabilities": probabilities,
                "log_probabilities": log_probabilities,
            }
        )
        if detailed:
            machines = [idx for idx, action in enumerate(selected) if action >= 2]
            chosen = selected[machines[0]] if machines else 0
            won = observed[machines[0]] if machines else 0
            trial_summaries.append(
                {
                    "trial": trial + 1,
                    "true_context": environment,
                    "p_left_prior": float(initial[0]),
                    "p_left_posterior": float(context[0]),
                    "concentration_left": float(counts[0]),
                    "concentration_right": float(counts[1]),
                    "choice": ACTIONS[chosen],
                    "choice_index": chosen,
                    "win": won,
                    "hint": 1 in selected,
                    "gamma_peak": max(max(row["precision"]) for row in per_step),
                    "max_surprise": max(row["surprise"] for row in per_step),
                    "state_prior_free_energy": kl_divergence(context, initial),
                    "inference_iterations": sum(row["precision_iterations"] for row in per_step),
                }
            )
    return trials, rows, trial_summaries


def simulate_explore(
    seed: int,
    *,
    n_trials: int = 32,
    alpha: float | None = None,
    rs: float | None = None,
    eta: float | None = None,
    beta: float | None = None,
    omega: float | None = None,
    reversal: bool = False,
    reversal_after: int | None = None,
    forced_trials: list[dict] | None = None,
    inference_mode: str = "reduced-exact-context",
    model: ExplorationModel | None = None,
    random_draws=None,
    observed_trials=None,
    observed_actions=None,
) -> dict:
    """Generate or condition explore–exploit trials using a declared inference mode."""
    n_trials = n_trials if forced_trials is None else len(forced_trials)
    if n_trials < 1:
        raise ValueError("need at least one trial")
    if model is not None and inference_mode not in {"factorized-mmp", "spm-publication"}:
        raise ValueError("An explicit explore model requires factorized marginal message passing")
    if (
        random_draws is not None or observed_trials is not None or observed_actions is not None
    ) and inference_mode != "spm-publication":
        raise ValueError(
            "Matched random draws or fixed observations require the SPM publication profile"
        )
    model = load_explore_model() if model is None else model
    alpha = model.alpha if alpha is None else alpha
    eta = model.eta if eta is None else eta
    beta = model.beta if beta is None else beta
    omega = model.omega if omega is None else omega
    if inference_mode in {"factorized-mmp", "spm-publication"}:
        result = run_explore_mmp(
            model,
            seed=seed,
            examples=forced_trials,
            n_trials=n_trials,
            alpha=alpha,
            rs=rs,
            eta=eta,
            beta=beta,
            omega=omega,
            reversal_after=(max(1, n_trials // 8) if reversal else None)
            if reversal_after is None
            else reversal_after,
            spm=inference_mode == "spm-publication",
            random_draws=random_draws,
            observed_trials=observed_trials,
            observed_actions=observed_actions,
        )
    elif inference_mode == "reduced-exact-context":
        trials, trace, summary = _explore_trials(
            rng=np.random.default_rng(seed),
            examples=forced_trials,
            n_trials=n_trials,
            alpha=alpha,
            rs=rs,
            eta=eta,
            beta=beta,
            omega=omega,
            reversal=reversal,
            detailed=True,
            reversal_after=reversal_after,
        )
        result = {
            "trials": trials,
            "trace": trace,
            "summary": summary,
            "policies": model.policies,
            "outcome_preferences": tuple(
                softmax(pref, axis=0)
                for pref in (model.preferences if rs is None else model.preferences_for(rs))
            ),
            "inference_mode": inference_mode,
        }
    else:
        raise ValueError(f"unknown explore–exploit inference mode {inference_mode!r}")
    return {
        **result,
        "seed": seed,
        "rs": model.risk_single[0] if rs is None else rs,
        "alpha": alpha,
        "eta": eta,
        "beta": beta,
        "omega": omega,
        "conditioning": (
            "fixed observations and actions"
            if observed_actions is not None
            else "fixed observations"
            if observed_trials is not None
            else "explicit teaching path"
            if forced_trials is not None
            else "seeded generation"
        ),
        "gnn_source": ["models/explore_exploit.md"],
    }


def replay_explore(
    trials: list[dict],
    *,
    alpha: float | None = None,
    rs: float | None = None,
    eta: float | None = None,
    beta: float | None = None,
    omega: float | None = None,
    return_probabilities: bool = False,
    inference_mode: str = "reduced-exact-context",
    return_action_log_weights: bool = False,
) -> Any:
    """Conditional log likelihood of actions given preceding observed outcomes."""
    if return_action_log_weights and (inference_mode != "spm-publication" or return_probabilities):
        raise ValueError("action log weights are available separately in the SPM profile")
    model = load_explore_model()
    alpha = model.alpha if alpha is None else alpha
    eta = model.eta if eta is None else eta
    beta = model.beta if beta is None else beta
    omega = model.omega if omega is None else omega
    if inference_mode in {"factorized-mmp", "spm-publication"}:
        replayed = run_explore_mmp(
            model,
            seed=None,
            examples=trials,
            n_trials=len(trials),
            alpha=alpha,
            rs=rs,
            eta=eta,
            beta=beta,
            omega=omega,
            reversal_after=None,
            record=False,
            spm=inference_mode == "spm-publication",
            record_action_log_weights=return_action_log_weights,
        )["trials"]
    elif inference_mode == "reduced-exact-context":
        replayed, _, _ = _explore_trials(
            rng=None,
            examples=trials,
            n_trials=len(trials),
            alpha=alpha,
            rs=rs,
            eta=eta,
            beta=beta,
            omega=omega,
            reversal=False,
            detailed=False,
        )
    else:
        raise ValueError(f"unknown explore–exploit inference mode {inference_mode!r}")
    if return_action_log_weights:
        return np.asarray([trial["action_log_weights"] for trial in replayed])
    probabilities = [trial["probabilities"] for trial in replayed]
    if return_probabilities:
        return probabilities
    return float(sum(sum(trial["log_probabilities"]) for trial in replayed))


def run_scenario(
    scenario_id: str, seed: int, *, model_path: Path | None = None, model_role: str | None = None
) -> dict:
    """Run one named experiment and return machine-readable rows and plot inputs."""
    if model_path is not None:
        override_source(scenario_id, model_role)
    if scenario_id in {"perception", "perception-figure3", "perception-figure5"}:
        return _perception(scenario_id.replace("-", "_"), model_path)
    if scenario_id == "hmm":
        return _hmm(model_path)
    if scenario_id in {"precision", "habitual"}:
        return _precision(scenario_id == "habitual", model_path)
    if scenario_id in EXPLORE_TRIALS:
        model = load_explore_model(model_path)
        case = int(scenario_id == "explore-seeking")
        return simulate_explore(
            seed,
            rs=float(model.risk_single[case]),
            forced_trials=[model.figure8_trial(case)],
            inference_mode="spm-publication",
            model=model,
        )
    if scenario_id in EXPLORE_LEARNING:
        model = load_explore_model(model_path)
        scenario = model.scenarios[3 if scenario_id.startswith("reversal") else 2]
        risk = float(model.risk_learning[int(not scenario_id.endswith("-rs3"))])
        # Three epochs each draw two states and three outcomes, plus two actions.
        tape = reference_uniforms(scenario_id, seed, count=17 * scenario.trials)
        result = simulate_explore(
            seed,
            n_trials=scenario.trials,
            rs=risk,
            reversal_after=scenario.reversal_after or None,
            inference_mode="spm-publication",
            model=model,
            random_draws=tape,
        )
        return {**result, "random_stream": "reference-uniforms" if tape is not None else "numpy"}
    if scenario_id.startswith("auditory-") and scenario_id in SCENARIOS:
        condition = scenario_id.removeprefix("auditory-")
        tape = reference_uniforms(scenario_id, seed)
        result = run_auditory_mmp(
            load_auditory_models(
                lower_path=model_path if model_role == "lower" else None,
                upper_path=model_path if model_role == "upper" else None,
            ),
            seed,
            condition.removesuffix("-intended"),
            script_fields=not condition.endswith("-intended"),
            random_draws=tape,
        )
        return {**result, "random_stream": "reference-uniforms" if tape is not None else "numpy"}
    raise ValueError(f"unknown tutorial scenario {scenario_id!r}")
