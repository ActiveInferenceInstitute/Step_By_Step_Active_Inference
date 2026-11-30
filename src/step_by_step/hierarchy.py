"""Auditory comparison using linked lower and upper marginal message passing."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import log_softmax, softmax

from .inference import (
    SPMCategoricalSampler,
    dirichlet_update,
    factorized_efe,
    factorized_mmp,
    normalize,
    policy_transitions,
    precision_updates,
)


def filtered_log_activity(firing: np.ndarray) -> np.ndarray:
    """Apply the tutorial ERP convention to synchronized activity samples."""
    log_rate = np.log(firing + 1 / 32)
    correction = np.sqrt(8 * np.log(2))

    def smooth(fwhm):
        sigma = fwhm / correction + np.finfo(float).eps
        return gaussian_filter1d(
            log_rate, sigma, axis=0, mode="reflect", radius=min(int(6 * sigma), len(log_rate))
        )

    return smooth(2) - smooth(16)


def _hidden_beliefs(weights, solver):
    return tuple(np.einsum("p,pts->ts", weights, q) for q in solver["beliefs"])


def run_auditory_mmp(
    model, seed: int, condition: str, *, script_fields: bool, random_draws=None
) -> dict:
    """Invert the GNN hierarchy using soft outcomes passed from the tone model.

    Script field selection follows the pinned implementation's precedence
    rules: the deterministic upper A is used when softened counts only occur
    under a2, and the subordinate d is read before its assigned descending D.
    The intended variant activates both the softened mapping and linked D.
    A matched replay can supply the reference uniforms in solver call order.
    """
    sampler = SPMCategoricalSampler(seed, random_draws)
    upper_tone = (
        model.script_sequence_tone_likelihood if script_fields else model.sequence_tone_likelihood
    )

    def with_report(value):
        return np.broadcast_to(value[..., None], (*value.shape, 3))

    schedule = model.schedules[condition].tolist()
    upper_counts = (
        None
        if script_fields and not model.script_has_likelihood_counts
        else (with_report(model.sequence_tone_likelihood_counts), model.sequence_feedback_counts)
    )
    trans = policy_transitions(
        (model.sequence_transition, model.phase_transition, model.report_transition),
        model.policy_controls,
    )
    lower_trans = (
        np.empty((1, 0, len(model.tone_initial_counts), len(model.tone_initial_counts))),
    )
    preferences = (model.tone_preference, model.feedback_preference)
    counts = (
        model.sequence_initial_counts,
        model.phase_initial_counts,
        model.report_initial_counts,
    )
    tone_counts = model.tone_initial_counts
    tone_likelihood_counts = model.tone_likelihood_counts
    summary, trials, trace = [], [], []
    for trial, truth in enumerate(schedule):
        upper_likelihoods = (
            tuple(normalize(values) for values in upper_counts)
            if upper_counts is not None
            else (with_report(upper_tone), model.sequence_feedback)
        )
        priors = tuple(normalize(values) for values in counts)
        phase = sampler.sample(model.phase_prior)
        report = sampler.sample(model.report_prior)
        policy = model.habit_prior.copy()
        active = policy > 0
        report_control = 0
        report_prob = model.habit_prior.copy()
        rate = model.beta
        states = tuple(np.tile(values, (model.horizon, 1)) for values in priors)
        upper = None
        soft_history, rows, tone_rates, sequence_rates = [], [], [], []
        for t in range(model.horizon):
            if t:
                truth = sampler.sample(model.sequence_transition[:, truth])
                phase = sampler.sample(model.phase_transition[:, phase])
                report = sampler.sample(model.report_transition[:, report, report_control])
                active = active & (policy > policy.max() * np.exp(-model.zeta))
            empirical_prior = np.einsum(
                "ospr,s,p,r->o", upper_likelihoods[0], *(q[t] for q in states)
            )
            linked_prior = model.tone_link @ empirical_prior
            lower_prior = normalize(tone_counts) if script_fields else linked_prior
            tone_counts_before = tone_counts
            true_tone_outcome = sampler.sample(model.sequence_tone_process[:, truth, phase])
            feedback = sampler.sample(model.sequence_feedback[:, truth, phase, report])
            tone_state = int(model.tone_link[:, true_tone_outcome].argmax())
            sound = sampler.sample(model.tone_process_likelihood[:, tone_state])
            tone_likelihood = normalize(tone_likelihood_counts)
            lower = factorized_mmp(
                (lower_prior,),
                lower_trans,
                (tone_likelihood,),
                [(sound,)],
                iterations=model.tone_iterations,
                tau=model.tone_tau,
                erp=model.tone_erp,
                log_epsilon=model.tone_log_epsilon,
                spm=True,
            )
            tone_posterior = lower["beliefs"][0][0, 0]
            soft_outcome = model.tone_link.T @ tone_posterior
            soft_history.append((soft_outcome, feedback))
            tone_counts = dirichlet_update(
                tone_counts, tone_posterior, model.tone_eta, model.tone_omega
            )
            expected_outcomes = (
                np.eye(len(tone_likelihood))[sound, :, None] * tone_posterior[None, :]
            )
            tone_likelihood_counts = dirichlet_update(
                tone_likelihood_counts, expected_outcomes, model.tone_eta, model.tone_omega
            )
            upper = factorized_mmp(
                priors,
                trans,
                upper_likelihoods,
                soft_history,
                initial=None if upper is None else upper["beliefs"],
                iterations=model.iterations,
                tau=model.tau,
                erp=model.erp,
                log_epsilon=model.log_epsilon,
                spm=True,
                active=active,
            )
            scores = factorized_efe(
                upper["beliefs"],
                upper_likelihoods,
                preferences,
                start=t,
                initial_counts=counts,
                likelihood_counts=upper_counts,
                spm=True,
                active=active,
                log_epsilon=model.log_epsilon,
            )
            precision = precision_updates(
                model.habit_prior[active],
                scores["expected_free_energy"][active],
                upper["marginal_free_energy"][active],
                beta=rate,
                beta_prior=model.beta,
                iterations=model.iterations,
                spm=True,
                log_epsilon=model.log_epsilon,
            )
            rate = float(precision["beta"][-1])
            policy = np.zeros_like(policy)
            policy_iterations = np.zeros((model.iterations, len(policy)))
            policy_iterations[:, active] = precision["policy_posterior"]
            policy = policy_iterations[-1]
            states = _hidden_beliefs(policy, upper)
            action_probabilities = None
            if t < model.horizon - 1:
                masses = np.bincount(
                    model.policy_controls[t, :, 2], weights=policy, minlength=len(priors[2])
                )
                possible = masses > 0
                action_probabilities = np.zeros_like(masses)
                action_probabilities[possible] = softmax(model.alpha * np.log(masses[possible]))
                report_control = sampler.sample(action_probabilities)
                if t == model.horizon - 2:
                    report_prob = action_probabilities[1:]

            low_iter = lower["iterations"][0][1:, 0, 0]
            high_iter = np.einsum("p,ips->is", policy, upper["iterations"][0][1:, :, 0])
            low = np.concatenate(
                [low_iter, np.repeat(low_iter[-1][None, :], len(high_iter), axis=0)]
            )
            old_high = high_iter[0] if not sequence_rates else sequence_rates[-1][-1]
            high = np.concatenate([np.repeat(old_high[None, :], len(low_iter), axis=0), high_iter])
            tone_rates.append(low)
            sequence_rates.append(high)
            posterior = states[0][t]
            row = {
                "trial": trial + 1,
                "epoch": t + 1,
                "true_sequence": truth,
                "phase": phase,
                "tone": ("high", "low")[sound],
                "tone_index": sound,
                "upper_tone_outcome": true_tone_outcome,
                "tone_process_state": tone_state,
                "report": report,
                "feedback": feedback,
                "p_high_prior": float(lower_prior[0]),
                "tone_prior_counts": tone_counts_before.tolist(),
                "linked_tone_prior": linked_prior.tolist(),
                "tone_evidence_upwards": soft_outcome.tolist(),
                "p_high": float(tone_posterior[0]),
                "p_global_deviant": float(posterior[2:].sum()),
                "tone_probabilities": tone_posterior.tolist(),
                "sequence_probabilities": posterior.tolist(),
                "report_probabilities": report_prob.tolist(),
                "action_probabilities": (
                    action_probabilities.tolist() if action_probabilities is not None else None
                ),
                "active_policies": active.tolist(),
                "tone_surprise": -float(np.log(max(tone_likelihood[sound] @ lower_prior, 1e-300))),
                "sequence_surprise": -float(np.log(max(soft_outcome @ empirical_prior, 1e-300))),
                "state_beliefs": {
                    name: q.tolist()
                    for name, q in zip(("sequence", "phase", "report"), states, strict=True)
                },
                "state_iterations": {
                    name: q.tolist()
                    for name, q in zip(
                        ("sequence", "phase", "report"), upper["iterations"], strict=True
                    )
                },
                "state_prediction_errors": {
                    name: np.einsum("p,ipts->its", policy, q).tolist()
                    for name, q in zip(
                        ("sequence", "phase", "report"), upper["prediction_error"], strict=True
                    )
                },
                "tone_state_iterations": lower["iterations"][0][:, 0, 0].tolist(),
                "tone_state_prediction_errors": lower["prediction_error"][0][:, 0, 0].tolist(),
                "tone_marginal_free_energy": float(lower["marginal_free_energy"][0]),
                "tone_likelihood_counts_after": tone_likelihood_counts.tolist(),
                "tone_prior_counts_after": tone_counts.tolist(),
                "marginal_free_energy": upper["marginal_free_energy"].tolist(),
                "expected_free_energy": scores["expected_free_energy"].tolist(),
                "policy_posterior": policy.tolist(),
                "policy_posterior_iterations": policy_iterations.tolist(),
                "precision": precision["gamma"].tolist(),
            }
            rows.append(row)
            trace.append(row)
        counts = tuple(
            dirichlet_update(previous, q[0], model.eta, model.omega)
            for previous, q in zip(counts, states, strict=True)
        )
        if upper_counts is not None:
            for epoch, (tone_outcome, feedback) in enumerate(soft_history):
                joint = np.einsum("i,j,k->ijk", *(q[epoch] for q in states))
                observed = (tone_outcome, np.eye(len(model.sequence_feedback))[feedback])
                upper_counts = tuple(
                    dirichlet_update(
                        values, np.einsum("o,ijk->oijk", outcome, joint), model.eta, model.omega
                    )
                    for values, outcome in zip(upper_counts, observed, strict=True)
                )
        lower_firing = np.concatenate(tone_rates)
        upper_firing = np.concatenate(sequence_rates)
        lower_erp = filtered_log_activity(lower_firing)
        upper_erp = filtered_log_activity(upper_firing)
        onset = 3 * (model.tone_iterations + model.iterations)
        low_window = np.arange(max(0, onset - 27), min(len(lower_erp), onset + 24))
        high_window = np.arange(max(0, onset - 1), min(len(upper_erp), onset + 44))
        gamma_iterations = np.concatenate([row["precision"][1:] for row in rows])
        dopamine = 8 * np.gradient(gamma_iterations) + gamma_iterations / 8
        for epoch, samples in enumerate(dopamine.reshape(model.horizon, model.iterations)):
            rows[epoch]["dopamine"] = samples.tolist()
        trials.append(
            {
                "trace": rows,
                "lower_firing": lower_firing,
                "upper_firing": upper_firing,
                "lower_erp": lower_erp,
                "upper_erp": upper_erp,
                "prior": priors[0],
                "state_prior_counts_after": counts,
                "phase_erp": (
                    lower_erp[low_window].sum(axis=1),
                    upper_erp[high_window].sum(axis=1),
                ),
                "phase_samples": (low_window - onset, high_window - onset),
                "report_precision": precision["gamma"],
                "dopamine": dopamine,
                "report_preferences": softmax(preferences[1][:, -1]),
            }
        )
        summary.append(
            {
                "trial": trial + 1,
                "true_sequence": truth,
                "report": report,
                "correct": feedback == 2,
                "prior_high_low": float(priors[0][2]),
                "posterior_high_low": float(states[0][0, 2]),
                "tone_surprise_at_4": rows[3]["tone_surprise"],
                "sequence_surprise_at_4": rows[3]["sequence_surprise"],
            }
        )
    return {
        "trace": trace,
        "summary": summary,
        "trials": trials,
        "condition": condition,
        "seed": seed,
        "random_draws_consumed": sampler.consumed,
        "inference_mode": "hierarchical-mmp-script-fields"
        if script_fields
        else "hierarchical-mmp-intended-fields",
        "report_controls": model.policy_controls[:, :, 2],
        "outcome_preferences": tuple(np.exp(log_softmax(item, axis=0)) for item in preferences),
        "gnn_source": ["models/auditory_tone.md", "models/auditory_hierarchy.md"],
    }
