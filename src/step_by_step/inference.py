"""Small, inspectable numerical forms of the tutorial's inference updates."""

import numpy as np
from scipy.special import log_softmax, softmax, xlogy

LOG_FLOOR = np.exp(-16)


def logp(values: np.ndarray) -> np.ndarray:
    """SPM-like finite logarithm for structural zeros in variational updates."""
    return np.log(np.maximum(values, LOG_FLOOR))


def normalize(values: np.ndarray, axis: int = 0) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    mass = values.sum(axis=axis, keepdims=True)
    if not np.isfinite(values).all() or (values < 0).any() or (mass <= 0).any():
        raise ValueError(
            "categorical distribution needs finite nonnegative values and positive mass"
        )
    return values / mass


class SPMCategoricalSampler:
    """Sample the source solver's strict cumulative categories, optionally on a shared tape."""

    def __init__(self, seed: int | None, random_draws=None):
        self.rng = np.random.default_rng(seed)
        self.draws = None if random_draws is None else iter(random_draws)
        self.consumed = 0

    def sample(self, probabilities) -> int:
        try:
            uniform = self.rng.random() if self.draws is None else next(self.draws)
        except StopIteration:
            raise ValueError("the reference random tape ended before the last sample") from None
        if not 0 <= uniform < 1:
            raise ValueError("reference random draws must lie in [0, 1)")
        self.consumed += 1
        selected = int(np.searchsorted(np.cumsum(probabilities), uniform, side="right"))
        if selected == len(probabilities):
            raise ValueError("sample draw lies outside the cumulative probability mass")
        return selected


def bayes_update(prior: np.ndarray, likelihood: np.ndarray) -> tuple[np.ndarray, float]:
    joint = np.asarray(prior) * np.asarray(likelihood)
    return normalize(joint), float(joint.sum())


def entropy(probabilities: np.ndarray, axis: int = 0) -> np.ndarray:
    return -np.sum(xlogy(probabilities, probabilities), axis=axis)


def kl_divergence(q: np.ndarray, p: np.ndarray) -> float:
    return float(np.sum(xlogy(q, q) - xlogy(q, p)))


def variational_free_energy(q: np.ndarray, prior: np.ndarray, likelihood: np.ndarray) -> float:
    """F(q) = KL(q || posterior) - log evidence for categorical perception."""
    posterior, evidence = bayes_update(prior, likelihood)
    return kl_divergence(q, posterior) - np.log(evidence)


def exact_hmm(
    prior: np.ndarray, transition: np.ndarray, likelihood: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Scaled forward filter and backward smoother for a fixed transition."""
    filtered = np.empty_like(likelihood, dtype=float)
    masses = np.empty(len(likelihood))
    for t, observation_likelihood in enumerate(likelihood):
        prediction = prior if t == 0 else transition @ filtered[t - 1]
        filtered[t], masses[t] = bayes_update(prediction, observation_likelihood)
    corrected = filtered.copy()
    backward = np.ones(len(prior))
    for t in range(len(likelihood) - 2, -1, -1):
        backward = transition.T @ (likelihood[t + 1] * backward) / masses[t + 1]
        corrected[t] = normalize(filtered[t] * backward)
    return filtered, corrected, float(np.log(masses).sum())


def message_passing(
    prior: np.ndarray,
    transition: np.ndarray,
    likelihood: np.ndarray,
    *,
    method: str = "marginal",
    iterations: int = 16,
    step_size: float = 0.25,
) -> dict:
    """Trace forward/backward messages and centered log-belief updates.

    Rows index the epoch being inferred. One sweep updates each epoch in
    chronological order, so its forward message can use the current sweep.
    """
    if method not in {"marginal", "variational"}:
        raise ValueError(f"unknown message passing method {method}")
    if iterations < 1 or not 0 < step_size <= 1:
        raise ValueError("require positive iterations and step size in (0, 1]")
    likelihood = np.asarray(likelihood)
    n_steps, n_states = likelihood.shape
    logits = np.zeros((n_steps, n_states))
    posterior = softmax(logits, axis=1)
    iterations_posterior = [posterior.copy()]
    deltas = []
    forward = []
    backward = []
    reverse = normalize(transition.T, axis=0)
    log_transition = logp(transition)
    for _ in range(iterations):
        error = np.empty_like(logits)
        left = np.empty_like(logits)
        right = np.empty_like(logits)
        for t in range(n_steps):
            if method == "marginal":
                left[t] = logp(prior if t == 0 else transition @ posterior[t - 1])
                right[t] = logp(reverse @ posterior[t + 1]) if t + 1 < n_steps else 0
                state_message = (left[t] + right[t]) / 2
            else:
                left[t] = logp(prior) if t == 0 else log_transition @ posterior[t - 1]
                right[t] = log_transition.T @ posterior[t + 1] if t + 1 < n_steps else 0
                state_message = left[t] + right[t]
            error[t] = state_message + logp(likelihood[t]) - logp(posterior[t])
            error[t] -= error[t].mean()
            logits[t] += step_size * error[t]
            posterior[t] = softmax(logits[t])
        iterations_posterior.append(posterior.copy())
        deltas.append(error)
        forward.append(left)
        backward.append(right)
    return {
        "posterior": np.asarray(iterations_posterior),
        "prediction_error": np.asarray(deltas),
        "forward_log_message": np.asarray(forward),
        "backward_log_message": np.asarray(backward),
    }


def efe_components(
    state: np.ndarray, likelihood: np.ndarray, preferences: np.ndarray
) -> dict[str, float]:
    """Decompose one step of G into risk/ambiguity and utility/information."""
    outcome = likelihood @ state
    ambiguity = float(entropy(likelihood) @ state)
    information = float(entropy(outcome)) - ambiguity
    risk = kl_divergence(outcome, preferences)
    utility = float(np.sum(xlogy(outcome, preferences)))
    return {
        "expected_free_energy": risk + ambiguity,
        "risk": risk,
        "ambiguity": ambiguity,
        "information_gain": information,
        "expected_log_preference": utility,
    }


def precision_updates(
    policy_prior: np.ndarray,
    efe: np.ndarray,
    vfe: np.ndarray,
    *,
    beta: float = 1.0,
    beta_prior: float | None = None,
    iterations: int = 16,
    psi: float = 2.0,
    spm: bool = False,
    log_epsilon: float = 1e-16,
) -> dict:
    """Trace the reciprocal-precision update from the policy prediction error."""
    if beta_prior is None:
        beta_prior = beta
    if (
        (beta == 0 if spm else beta <= 0)
        or beta_prior <= 0
        or psi < 1
        or iterations < 1
        or not np.isfinite(beta)
    ):
        raise ValueError("invalid precision update settings")
    efe = np.asarray(efe)
    vfe = np.asarray(vfe)
    prior_logit = (
        np.log(np.asarray(policy_prior) + log_epsilon) if spm else logp(normalize(policy_prior))
    )
    gamma = [1 / beta]
    beta_trace = [beta]
    errors = []
    policy = []
    prior_policy = []
    for _ in range(iterations):
        logit = prior_logit - gamma[-1] * efe
        before = softmax(logit)
        after = softmax(logit - vfe)
        g_error = float((after - before) @ -efe)
        proposal = beta + (beta_prior - beta - g_error) / psi
        # The notebook recurrence previously safeguarded the rate for edited models.
        # The publication-era implementation uses the update without a clamp.
        beta = proposal if spm else max(proposal, 1e-4)
        gamma.append(1 / beta)
        beta_trace.append(beta)
        errors.append(g_error)
        policy.append(after)
        prior_policy.append(before)
    return {
        "gamma": np.asarray(gamma),
        "beta": np.asarray(beta_trace),
        "g_error": np.asarray(errors),
        "policy_prior": np.asarray(prior_policy),
        "policy_posterior": np.asarray(policy),
    }


def dirichlet_update(
    concentrations: np.ndarray, expected_counts: np.ndarray, eta: float, omega: float
) -> np.ndarray:
    """Publication-era concentration update. Omega is retained old mass."""
    if not 0 <= eta <= 1 or not 0 <= omega <= 1:
        raise ValueError("eta and omega must be between 0 and 1")
    concentrations = np.asarray(concentrations)
    return omega * concentrations + eta * expected_counts * (concentrations > 0)


def likelihood_novelty(concentrations: np.ndarray, state: np.ndarray) -> float:
    """First-order parameter information gain appearing in equations (39)-(40)."""
    concentrations = np.asarray(concentrations)
    likelihood = normalize(concentrations)
    weights = parameter_information(concentrations)
    return float((likelihood @ state) @ (weights @ state))


def policy_transitions(transition_models, controls: np.ndarray) -> tuple[np.ndarray, ...]:
    """Select transition columns for zero-based controls (transition, policy, factor)."""
    actions = np.asarray(controls)
    result = []
    for f, model in enumerate(transition_models):
        matrix = np.asarray(model)
        if matrix.ndim == 2:
            matrix = matrix[..., None]
        selected = actions[:, :, f].T
        if np.any(selected < 0) or np.any(selected >= matrix.shape[2]):
            raise ValueError("policy references an unavailable factor control")
        result.append(np.moveaxis(matrix, 2, 0)[selected])
    return tuple(result)


def _likelihood_message(likelihood: np.ndarray, beliefs, factor: int) -> np.ndarray:
    """Marginalize a joint likelihood over all factors except the updated factor."""
    axes = "abcdefghijlmnopqrstuvwxyz"[: likelihood.ndim]
    return (
        np.einsum(
            ",".join([axes, *("k" + axis for f, axis in enumerate(axes) if f != factor)])
            + "->k"
            + axes[factor],
            likelihood,
            *(belief for f, belief in enumerate(beliefs) if f != factor),
        )
        if len(beliefs) > 1
        else np.broadcast_to(likelihood, beliefs[0].shape)
    )


def factorized_mmp(
    priors,
    transitions,
    likelihoods,
    observations,
    *,
    iterations: int = 16,
    tau: float = 12,
    erp: float = 1,
    log_epsilon: float = 1e-16,
    initial=None,
    terminal: str = "script",
    record: bool = True,
    spm: bool = False,
    active=None,
) -> dict:
    """Policy-conditioned marginal message passing for one observation time.

    Transition arrays have axes (policy, transition epoch, next, previous).
    Likelihood arrays have axes (outcome, state factor 1, ...). Observations
    contain integer outcomes or soft observation vectors for each modality
    at each observed epoch. Beliefs have axes (policy, represented epoch,
    state); the optional history prepends an inference iteration axis.

    The script variant uses one forward message at the terminal epoch; the
    Table 2 variant keeps the displayed 1/2 weight at that boundary. Both
    use the normalized transpose for their backward message. The SPM profile
    applies its first-four-iteration convergence gate and freezes inactive
    policies after the global ERP reset.
    """
    if min(iterations, tau, erp, log_epsilon) <= 0 or terminal not in ("script", "table-2"):
        raise ValueError("invalid marginal message-passing settings")
    if len(priors) != len(transitions) or not priors or not likelihoods:
        raise ValueError(
            "use one prior and transition array per factor, with at least one modality"
        )
    transitions = tuple(np.asarray(matrix, dtype=float) for matrix in transitions)
    policies, duration = np.shape(transitions[0])[:2]
    active = np.ones(policies, dtype=bool) if active is None else np.asarray(active, dtype=bool)
    if active.shape != (policies,) or not active.any():
        raise ValueError("choose at least one active modeled policy")
    horizon = duration + 1
    state_shape = tuple(len(prior) for prior in priors)
    if len(observations) > horizon:
        raise ValueError("observations exceed the modeled horizon")
    for shape, matrix in zip(state_shape, transitions, strict=True):
        if np.shape(matrix) != (policies, duration, shape, shape):
            raise ValueError("invalid factor transition shape")
    if any(np.shape(emission)[1:] != state_shape for emission in likelihoods):
        raise ValueError("likelihood factor axes do not match the priors")
    observed_likelihoods = []
    for row in observations:
        if len(row) != len(likelihoods):
            raise ValueError("each observation epoch must supply every modality")
        combined = np.ones(state_shape)
        for emission, value in zip(likelihoods, row, strict=True):
            if value is None:
                continue
            if isinstance(value, (int, np.integer)):
                if not 0 <= value < len(emission):
                    raise ValueError("observation lies outside a modality's support")
                combined *= emission[value]
            else:
                soft = normalize(value)
                if soft.shape != (len(emission),):
                    raise ValueError("soft observation does not match its modality")
                combined *= np.tensordot(soft, emission, axes=1)
        observed_likelihoods.append(combined)

    def ln(p):
        return np.log(p + log_epsilon)

    reverse = []
    for matrix in transitions:
        backwards = matrix.swapaxes(-2, -1)
        masses = backwards.sum(axis=-2, keepdims=True)
        reverse.append(
            np.divide(
                backwards,
                masses,
                out=np.full_like(backwards, 1 / backwards.shape[-2]),
                where=masses > 0,
            )
        )
    beliefs = (
        [np.full((policies, horizon, states), 1 / states) for states in state_shape]
        if initial is None
        else [softmax(ln(factor) / erp, axis=-1) for factor in initial]
    )
    if initial is None:
        for belief, prior in zip(beliefs, priors, strict=True):
            belief[:, 0] = softmax(ln(prior) / erp)
    if initial is not None and [q.shape for q in beliefs] != [
        (policies, horizon, states) for states in state_shape
    ]:
        raise ValueError("initial policy beliefs do not match modeled axes")

    history = [tuple(q.copy() for q in beliefs)] if record else []
    messages = (
        {
            name: tuple(np.empty((iterations, *q.shape)) for q in beliefs)
            for name in (
                "prediction_error",
                "forward_log_message",
                "backward_log_message",
                "likelihood_log_message",
            )
        }
        if record
        else {}
    )
    costs = np.zeros((iterations, policies))
    factors = len(priors)
    improvement = np.ones(policies)
    for iteration in range(iterations):
        updating = active & ((improvement > np.exp(-8)) | (iteration >= 4)) if spm else active
        if iteration:
            costs[iteration, active & ~updating] = costs[iteration - 1, active & ~updating]
        for epoch in range(horizon):
            has_backward = epoch < duration
            for f, (matrix, backwards, q, prior) in enumerate(
                zip(transitions, reverse, beliefs, priors, strict=True)
            ):
                current = q[:, epoch]
                forward = (
                    ln(matrix[:, epoch - 1] @ q[:, epoch - 1, :, None])[..., 0]
                    if epoch
                    else np.broadcast_to(ln(prior), current.shape)
                )
                backward = (
                    ln(backwards[:, epoch] @ q[:, epoch + 1, :, None])[..., 0]
                    if has_backward
                    else np.zeros_like(current)
                )
                observed = (
                    ln(
                        _likelihood_message(
                            observed_likelihoods[epoch], [belief[:, epoch] for belief in beliefs], f
                        )
                    )
                    if epoch < len(observed_likelihoods)
                    else np.zeros_like(current)
                )
                log_current = ln(current)
                script_error = forward + backward + (1 + has_backward) * (observed - log_current)
                if terminal == "script":
                    contribution = -0.5 * script_error
                    if 0 < epoch < duration:
                        contribution += (factors - 1) * observed / factors
                    error = script_error - script_error.mean(axis=-1, keepdims=True)
                else:
                    delta = 0.5 * (forward + backward) + observed - log_current
                    contribution = -delta + (factors - 1) * observed / factors
                    error = delta - delta.mean(axis=-1, keepdims=True)
                costs[iteration, updating] += (current[updating] * contribution[updating]).sum(
                    axis=-1
                )
                if record:
                    for name, vector in zip(
                        messages, (error, forward, backward, observed), strict=True
                    ):
                        messages[name][f][iteration, :, epoch] = np.where(
                            updating[:, None], vector, 0
                        )
                q[updating, epoch] = softmax(log_current[updating] + error[updating] / tau, axis=-1)
        if spm and iteration:
            # SPM compares changes in negative free energy.
            improvement = costs[iteration - 1] - costs[iteration]
        if record:
            history.append(tuple(q.copy() for q in beliefs))
    return {
        "beliefs": tuple(beliefs),
        "iterations": tuple(np.stack(factor) for factor in zip(*history)) if record else (),
        "marginal_free_energy": costs[-1],
        "marginal_free_energy_iterations": costs,
        **messages,
    }


def _joint_columns(values) -> np.ndarray:
    """Take products across conditionally independent axes, retaining the final state axis."""
    joint = values[0]
    for item in values[1:]:
        joint = (joint[:, None, :] * item[None, :, :]).reshape(-1, joint.shape[-1])
    return joint


def factorized_efe(
    beliefs,
    likelihoods,
    preferences,
    *,
    start: int,
    initial_counts=None,
    likelihood_counts=None,
    spm: bool = False,
    active=None,
    log_epsilon: float = 1e-16,
) -> dict:
    """Score every policy on the same remaining (possibly present-inclusive) horizon.

    Categorical outcomes are independent given the joint hidden state, but
    generally dependent under the predictive distribution. State information
    is therefore computed on their joint, not summed across modalities.
    Preference tensors hold logits in (outcome, epoch) order.
    """
    policies, horizon = beliefs[0].shape[:2]
    if not 0 <= start <= horizon:
        raise ValueError("invalid policy evaluation start epoch")
    joint = np.ones((policies, horizon, 1))
    for factor in beliefs:
        joint = (joint[..., :, None] * factor[..., None, :]).reshape(policies, horizon, -1)
    state_count = joint.shape[-1]
    emissions = tuple(np.asarray(item).reshape(-1, state_count) for item in likelihoods)
    joint_emission = _joint_columns(emissions)
    if spm:
        # SPM's spm_MDP_G accumulates only states above exp(-16) and uses
        # the same additive offset in the two outcome entropy terms.
        cutoff = np.exp(-16)
        retained = np.where(joint > cutoff, joint, 0)
        predictions = retained @ joint_emission.T
        ambiguity = retained @ -(joint_emission * np.log(joint_emission + cutoff)).sum(axis=0)
        predictive_entropy = -(predictions * np.log(predictions + cutoff)).sum(axis=-1)
    else:
        predictions = joint @ joint_emission.T
        ambiguity = joint @ entropy(joint_emission)
        predictive_entropy = entropy(predictions, axis=-1)
    information = predictive_entropy - ambiguity
    utility = np.zeros((policies, horizon))
    predicted_modalities = []
    novelty = np.zeros((policies, horizon))
    for index, (emission, preference) in enumerate(zip(emissions, preferences, strict=True)):
        forecast = joint @ emission.T
        predicted_modalities.append(forecast)
        log_preference = (
            np.log(softmax(preference, axis=0) + log_epsilon)
            if spm
            else log_softmax(preference, axis=0)
        )
        utility += (forecast * log_preference.T).sum(axis=-1)
        if likelihood_counts is not None and likelihood_counts[index] is not None:
            counts = np.asarray(likelihood_counts[index]).reshape(-1, state_count)
            weights = (
                spm_parameter_information(counts, log_epsilon) * (counts > 0)
                if spm
                else parameter_information(counts)
            )
            novelty += (forecast * (joint @ weights.T)).sum(axis=-1)
    prior_novelty = np.zeros(policies)
    if initial_counts is not None:
        for factor, counts in zip(beliefs, initial_counts, strict=True):
            if counts is not None:
                weights = (
                    spm_parameter_information(counts, log_epsilon)
                    if spm
                    else parameter_information(counts)
                )
                prior_novelty += factor[:, 0] @ weights
    risk = -utility - predictive_entropy
    components = {
        "risk": risk[:, start:].sum(axis=1),
        "ambiguity": ambiguity[:, start:].sum(axis=1),
        "information_gain": information[:, start:].sum(axis=1),
        "expected_log_preference": utility[:, start:].sum(axis=1),
        "novelty": novelty[:, start:].sum(axis=1) + prior_novelty,
    }
    components["expected_free_energy"] = (
        components["risk"] + components["ambiguity"] - components["novelty"]
    )
    if active is not None:
        components = {name: np.where(active, values, 0) for name, values in components.items()}
    return {**components, "outcome_forecasts": tuple(predicted_modalities)}


def parameter_information(counts: np.ndarray) -> np.ndarray:
    """Positive reciprocal-count form underlying SPM's negative novelty weights."""
    values = np.asarray(counts, dtype=float)
    support = values > 0
    reciprocal = np.divide(1.0, values, out=np.zeros_like(values), where=support)
    total = values.sum(axis=0)
    inv_total = np.divide(1.0, total, out=np.zeros_like(total), where=total > 0)
    return np.where(support, 0.5 * (reciprocal - inv_total), 0.0)


def spm_parameter_information(counts: np.ndarray, epsilon: float = 1e-16) -> np.ndarray:
    """Return the negative of the tutorial solver's epsilon-offset spm_wnorm."""
    supported = np.asarray(counts, dtype=float) + epsilon
    return 0.5 * (1 / supported - 1 / supported.sum(axis=0))
