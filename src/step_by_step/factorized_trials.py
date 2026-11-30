"""Policy-conditioned inversion of observed or generated explore–exploit trials."""

from dataclasses import dataclass

import numpy as np
from scipy.special import log_softmax, softmax

from .inference import (
    SPMCategoricalSampler,
    dirichlet_update,
    factorized_efe,
    factorized_mmp,
    kl_divergence,
    normalize,
    policy_transitions,
    precision_updates,
)

_ACTIONS = ("start", "hint", "left", "right")
_FACTORS = ("context", "behavior")
_MESSAGES = {
    "state_prediction_errors": "prediction_error",
    "forward_log_messages": "forward_log_message",
    "backward_log_messages": "backward_log_message",
    "likelihood_log_messages": "likelihood_log_message",
}


def _sample(rng, probabilities):
    if np.count_nonzero(probabilities) == 1:
        return int(np.argmax(probabilities))
    return int(rng.choice(len(probabilities), p=probabilities))


def _mixture(weights, beliefs):
    return tuple(np.einsum("p,pts->ts", weights, factor) for factor in beliefs)


def _named(values):
    return {name: value.tolist() for name, value in zip(_FACTORS, values, strict=True)}


def _encoded_obs(action, outcome, location=None):
    location = action if location is None else location
    if action == 0 and outcome == 0:
        return (0, 0, location)
    if action == 1 and outcome in (0, 1):
        return (1 + outcome, 0, location)
    if action in (2, 3) and outcome in (0, 1):
        return (0, 1 + outcome, location)
    raise ValueError(f"invalid outcome {outcome} for action {action}")


@dataclass(frozen=True)
class _Epoch:
    averaged: tuple
    state: dict
    score: dict
    policy: np.ndarray
    policy_prior: np.ndarray
    beta: float
    precision: dict
    active: np.ndarray

    @property
    def free_energy(self):
        return float(
            self.policy @ self.state["marginal_free_energy"]
            + kl_divergence(self.policy, self.policy_prior)
        )

    def fields(self):
        policy_iterations = np.zeros((len(self.precision["g_error"]), len(self.policy)))
        policy_iterations[:, self.active] = self.precision["policy_posterior"]
        return {
            "state_beliefs": _named(self.averaged),
            "state_policy_beliefs": _named(self.state["beliefs"]),
            "state_iterations": _named(self.state["iterations"]),
            "policy_iterations": policy_iterations.tolist(),
            "marginal_free_energy_iterations": self.state[
                "marginal_free_energy_iterations"
            ].tolist(),
            "policy_active": self.active.tolist(),
            **{target: _named(self.state[key]) for target, key in _MESSAGES.items()},
        }


def _epoch_inference(
    model,
    priors,
    transitions,
    preferences,
    observations,
    active,
    previous,
    counts,
    beta,
    record,
    *,
    spm=False,
):
    state = factorized_mmp(
        priors,
        transitions,
        model.likelihoods,
        observations,
        iterations=model.iterations,
        tau=model.tau,
        erp=model.erp,
        log_epsilon=model.log_epsilon,
        initial=None if previous is None else previous.state["beliefs"],
        record=record,
        spm=spm,
        active=active if spm else None,
    )
    score = factorized_efe(
        state["beliefs"],
        model.likelihoods,
        preferences,
        start=len(observations) - 1,
        initial_counts=counts,
        spm=spm,
        active=active if spm else None,
        log_epsilon=model.log_epsilon,
    )
    precision = precision_updates(
        model.habit_prior[active],
        score["expected_free_energy"][active],
        state["marginal_free_energy"][active],
        beta=beta if previous is None else previous.beta,
        beta_prior=beta,
        iterations=model.iterations,
        psi=model.precision_step_divisor,
        spm=spm,
        log_epsilon=model.log_epsilon,
    )
    policy = np.zeros(len(active))
    policy_prior = policy.copy()
    policy[active] = precision["policy_posterior"][-1]
    policy_prior[active] = precision["policy_prior"][-1]
    return _Epoch(
        _mixture(policy, state["beliefs"]),
        state,
        score,
        policy,
        policy_prior,
        float(precision["beta"][-1]),
        precision,
        active,
    )


def _action_log_weights(policy, actions, eligible, *, spm=False):
    if spm:
        # The original solver pools all policy mass before it applies action precision.
        mass = np.zeros(len(_ACTIONS))
        np.add.at(mass, actions, policy)
        with np.errstate(divide="ignore"):
            return np.log(mass)
    logits = np.full(len(_ACTIONS), -np.inf)
    np.logaddexp.at(logits, actions[eligible], np.log(np.maximum(policy[eligible], 1e-300)))
    return logits


def _evidence(previous, likelihoods, observed, actions_for_epoch, action, epoch):
    compatible = actions_for_epoch == action
    weights = (
        normalize(previous.policy * compatible)
        if (previous.policy * compatible).sum()
        else (normalize(compatible.astype(float)))
    )
    joint = np.ones(likelihoods[0].shape[1:])
    for emission, outcome in zip(likelihoods, observed, strict=True):
        joint *= emission[outcome]
    state_by_policy = previous.state["beliefs"]
    likelihood = np.einsum(
        "xy,px,py->p", joint, state_by_policy[0][:, epoch], state_by_policy[1][:, epoch]
    )
    forecasts = [weights @ item[:, epoch] for item in previous.score["outcome_forecasts"]]
    return max(float(weights @ likelihood), 1e-300), forecasts


def run_explore_mmp(
    model,
    *,
    seed: int | None,
    n_trials: int,
    alpha: float,
    rs: float | None,
    eta: float,
    beta: float,
    omega: float,
    reversal_after: int | None,
    examples=None,
    record: bool = True,
    spm: bool = False,
    random_draws=None,
    observed_trials=None,
    observed_actions=None,
    record_action_log_weights=False,
) -> dict:
    """Run the source-structured MMP model with separate process and inference arrays.

    The SPM profile follows the publication-era policy window and trial sampler.
    Recorded uniform draws can bind sample decisions across runtime RNGs.
    The source fitting callback fixes observations with `observed_trials`.
    A fitted replay can also fix the actual choices while sampling hidden states.
    The teaching profile lets an observed valid path recover continuation
    support even if its probability fell outside the policy window.
    """
    if min(alpha, beta, omega) <= 0 or max(eta, omega) > 1 or eta < 0:
        raise ValueError("invalid explore–exploit parameters")
    rng = np.random.default_rng(seed)
    if random_draws is not None and not spm:
        raise ValueError("a reference random tape requires the SPM profile")
    if observed_actions is not None and observed_trials is None:
        raise ValueError("fixed actions require fixed observations")
    if observed_trials is not None:
        if not spm or examples is not None:
            raise ValueError("fixed observations require the SPM profile without example paths")
        observations_array = np.asarray(observed_trials)
        if observations_array.shape != (n_trials, model.horizon, len(model.likelihoods)):
            raise ValueError("fixed observations must index trial, epoch, and modality")
        if (
            not np.isfinite(observations_array).all()
            or not np.equal(observations_array, np.trunc(observations_array)).all()
        ):
            raise ValueError("fixed observations must contain categorical indices")
        observed_trials = observations_array.astype(int)
        for modality, likelihood in enumerate(model.likelihoods):
            observed = observed_trials[:, :, modality]
            if (observed < 0).any() or (observed >= len(likelihood)).any():
                raise ValueError("fixed observation lies outside a modality's support")
    if observed_actions is not None:
        actions_array = np.asarray(observed_actions)
        if (
            actions_array.shape != (n_trials, model.horizon - 1)
            or not np.isfinite(actions_array).all()
            or not np.equal(actions_array, np.trunc(actions_array)).all()
            or np.any((actions_array < 0) | (actions_array >= len(_ACTIONS)))
        ):
            raise ValueError("fixed actions must index an allowed category at each decision")
        observed_actions = actions_array.astype(int)
    source_sampler = SPMCategoricalSampler(seed, random_draws) if spm else None

    def sample(probabilities):
        if source_sampler is None:
            return _sample(rng, probabilities)
        return source_sampler.sample(probabilities)

    transitions = policy_transitions(
        (model.context_transition, model.behavior_transition), model.policy_controls
    )
    preferences = [p.copy() for p in model.preferences]
    if rs is not None:
        preferences[1][2] = rs * model.win_basis
    context_counts = model.initial_counts.copy()
    behavior_counts = model.initial_behavior_counts.copy()
    trial_records = []
    all_steps = []
    summaries = []
    initial_records = []
    for trial in range(n_trials):
        example = None if examples is None else examples[trial]
        fixed_observations = None if observed_trials is None else observed_trials[trial]
        if example is not None and (len(example["actions"]) != 2 or len(example["outcomes"]) != 2):
            raise ValueError("each explore–exploit replay trial requires two actions and outcomes")
        process_prior = (
            model.process_context_prior_reversed
            if reversal_after is not None and trial >= reversal_after
            else model.process_context_prior
        )
        world_context = (
            int(example.get("context", -1)) if example is not None else sample(process_prior)
        )
        world_location = (
            int(model.process_behavior_prior.argmax())
            if example is not None
            else sample(model.process_behavior_prior)
        )
        if fixed_observations is not None:
            observation = tuple(fixed_observations[0])
        elif world_context >= 0 and example is None:
            observation = tuple(
                sample(emission[:, world_context, world_location])
                for emission in model.process_likelihoods
            )
        elif example is not None and "observations" in example:
            observation = tuple(example["observations"][0])
        else:
            observation = _encoded_obs(0, 0, world_location)
        observations = [observation]
        hidden = [(world_context, world_location)]
        all_policies = np.ones_like(model.habit_prior, dtype=bool) if spm else model.habit_prior > 0
        eligible = all_policies.copy()
        priors = (normalize(context_counts), normalize(behavior_counts))
        counts = (context_counts, behavior_counts)
        epoch = _epoch_inference(
            model,
            priors,
            transitions,
            preferences,
            observations,
            all_policies,
            None,
            counts,
            beta,
            record,
            spm=spm,
        )
        if record:
            initial_records.append(
                {
                    "trial": trial + 1,
                    "observation_epoch": 1,
                    "observed_modalities": observation,
                    "policy_posterior": epoch.policy.tolist(),
                    "policy_prior": epoch.policy_prior.tolist(),
                    "expected_free_energy": epoch.score["expected_free_energy"].tolist(),
                    "variational_free_energy": epoch.state["marginal_free_energy"].tolist(),
                    "aggregate_free_energy": epoch.free_energy,
                    "precision": epoch.precision["gamma"].tolist(),
                    **epoch.fields(),
                }
            )
        steps = []
        actions = []
        outcomes = []
        probabilities = []
        log_probabilities = []
        action_log_weights = []
        for step, possible in enumerate(model.policies):
            weights = _action_log_weights(epoch.policy, possible, eligible, spm=spm)
            logp_action = log_softmax(alpha * weights)
            if record_action_log_weights:
                action_log_weights.append(weights)
            if example is not None:
                action = int(example["actions"][step])
            elif observed_actions is not None:
                action = int(observed_actions[trial, step])
            else:
                action = sample(np.exp(logp_action))
            if not 0 <= action < len(_ACTIONS) or (
                not spm and not np.isfinite(logp_action[action])
            ):
                raise ValueError(
                    f"action {action} is outside admissible policy paths at step {step + 1}"
                )
            if example is None:
                world_context = sample(model.process_context_transition[:, world_context])
                world_location = sample(
                    model.process_behavior_transition[:, world_location, action]
                )
                if fixed_observations is None:
                    observation = tuple(
                        sample(emission[:, world_context, world_location])
                        for emission in model.process_likelihoods
                    )
                    observed_action = action
                else:
                    observation = tuple(fixed_observations[step + 1])
                    observed_action = int(observation[2])
                outcome = (
                    0 if observed_action == 0 else observation[0 if observed_action == 1 else 1] - 1
                )
            else:
                outcome = int(example["outcomes"][step])
                world_location = action
                observation = (
                    tuple(example["observations"][step + 1])
                    if "observations" in example
                    else _encoded_obs(action, outcome)
                )
            observations.append(observation)
            hidden.append((world_context, world_location))
            actions.append(action)
            outcomes.append(outcome)
            probabilities.append(float(np.exp(logp_action[action])))
            log_probabilities.append(
                float(np.log(probabilities[-1] + np.finfo(float).eps))
                if spm
                else float(logp_action[action])
            )
            compatible = eligible & (possible == action)
            peak = epoch.policy.max()
            active = epoch.active & (epoch.policy > peak * np.exp(-model.zeta))
            if not spm and not (active & compatible).any():
                active |= compatible
            advanced = _epoch_inference(
                model,
                priors,
                transitions,
                preferences,
                observations,
                active,
                epoch,
                counts,
                beta,
                record,
                spm=spm,
            )
            eligible = compatible
            if record:
                evidence, forecasts = _evidence(
                    epoch, model.likelihoods, observation, possible, action, step + 1
                )
                costs = advanced.state["marginal_free_energy"]
                after = advanced.averaged[0][step + 1]
                row = {
                    "trial": trial + 1,
                    "step": step + 1,
                    "observation_epoch": step + 2,
                    "true_context": hidden[0][0],
                    "true_state": hidden[-1],
                    "action": _ACTIONS[action],
                    "action_index": action,
                    "outcome_index": outcome,
                    "observed_modalities": observation,
                    "p_action": probabilities[-1],
                    "outcome_probability": evidence,
                    "surprise": -float(np.log(evidence)),
                    "p_left_prior": float(epoch.averaged[0][step + 1, 0]),
                    "p_left_after": float(after[0]),
                    "policy_before_choice": epoch.policy.tolist(),
                    "policy_posterior": advanced.policy.tolist(),
                    "policy_prior_after": advanced.policy_prior.tolist(),
                    "expected_free_energy": epoch.score["expected_free_energy"].tolist(),
                    "post_observation_efe": advanced.score["expected_free_energy"].tolist(),
                    "information_gain": epoch.score["information_gain"].tolist(),
                    "utility": epoch.score["expected_log_preference"].tolist(),
                    "risk": epoch.score["risk"].tolist(),
                    "ambiguity": epoch.score["ambiguity"].tolist(),
                    "novelty": epoch.score["novelty"].tolist(),
                    "aggregate_free_energy": advanced.free_energy,
                    "forecast_outcomes": [forecast.tolist() for forecast in forecasts],
                    "state_average_after": after.tolist(),
                    "precision_iterations": model.iterations,
                    "action_probabilities": np.exp(logp_action).tolist(),
                    "variational_free_energy": costs.tolist(),
                    "precision": advanced.precision["gamma"].tolist(),
                    "efe_prediction_error": advanced.precision["g_error"].tolist(),
                    **advanced.fields(),
                }
                steps.append(row)
                all_steps.append(row)
            epoch = advanced

        trial_records.append(
            {
                "context": hidden[0][0],
                "actions": actions,
                "outcomes": outcomes,
                "observations": observations,
                "states": hidden,
                "probabilities": probabilities,
                "log_probabilities": log_probabilities,
            }
        )
        if record_action_log_weights:
            trial_records[-1]["action_log_weights"] = action_log_weights
        post_context, post_behavior = (q[0] for q in epoch.averaged)
        context_counts = dirichlet_update(context_counts, post_context, eta, omega)
        behavior_counts = dirichlet_update(behavior_counts, post_behavior, eta, omega)
        if record:
            played = next((i for i, action in enumerate(actions) if action >= 2), None)
            chosen = 0 if played is None else actions[played]
            win = 0 if played is None else outcomes[played]
            summaries.append(
                {
                    "trial": trial + 1,
                    "true_context": hidden[0][0],
                    "p_left_prior": float(priors[0][0]),
                    "p_left_posterior": float(post_context[0]),
                    "concentration_left": float(context_counts[0]),
                    "concentration_right": float(context_counts[1]),
                    **({"concentration_behavior": behavior_counts.tolist()} if spm else {}),
                    "choice": _ACTIONS[chosen],
                    "choice_index": chosen,
                    "win": win,
                    "hint": 1 in actions,
                    "gamma_peak": max(max(row["precision"]) for row in steps),
                    "max_surprise": max(row["surprise"] for row in steps),
                    "state_prior_free_energy": kl_divergence(post_context, priors[0]),
                    "inference_iterations": model.iterations * len(observations),
                }
            )
    return {
        "trials": trial_records,
        "trace": all_steps,
        "summary": summaries,
        "initial_inference": initial_records,
        "policies": model.policies,
        "outcome_preferences": tuple(softmax(p, axis=0) for p in preferences),
        "inference_mode": "spm-publication" if spm else "factorized-mmp",
        **({"random_draws_used": source_sampler.consumed} if source_sampler else {}),
        "axis_order": {
            "state_beliefs": ["represented_epoch", "state"],
            "state_policy_beliefs": ["policy", "represented_epoch", "state"],
            "state_iterations": ["iteration", "policy", "represented_epoch", "state"],
            "state_messages": ["iteration", "policy", "represented_epoch", "state"],
            "policy_iterations": ["iteration", "policy"],
        },
    }
