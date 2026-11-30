"""Infer parameters by replaying the GNN explore–exploit task on observed choices.

The first-level approximation fits a Gaussian around the posterior mode in
log/logit coordinates. Group comparison uses the two fits to the same data
from each participant. A two-stage Gaussian empirical Bayes approximation
uses the participants' fitted uncertainties in the group model.
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import islice, product
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize, minimize_scalar
from scipy.special import betainc, digamma, expit, gammaln, log_softmax, logsumexp, softmax, xlogy
from scipy.stats import pearsonr

from .gnn_models import load_explore_model
from .simulations import replay_explore, simulate_explore
from .spm_laplace import fit_spm_laplace

PARAMETERS = ("alpha", "rs", "eta")
PRIOR = np.array([np.log(16.0), np.log(5.0), 0.0])
PRIOR_VARIANCE = 0.25
ACTION_CODES = {"start": 0, "hint": 1, "left": 2, "right": 3}
OUTCOME_CODES = {
    "start": {"none": 0},
    "hint": {"left": 0, "right": 1},
    "left": {"loss": 0, "win": 1},
    "right": {"loss": 0, "win": 1},
}
SECOND_CHOICES = {0: (0,), 1: (2, 3), 2: (0,), 3: (0,)}
CSV_FIELDS = ("participant", "trial", "decision", "action", "outcome")


def load_behavior_csv(path: str | Path) -> dict[str, list[dict]]:
    """Load long-form choices and observations, grouped into ordered trials.

    Action and outcome occur in that order within every decision row. Decision
    indexes 1 and 2 are relative to the implicit initial start observation.
    """
    observed: dict[str, dict[int, dict[int, tuple[int, int]]]] = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        rows = iter(reader)
        try:
            fields = tuple(reader.fieldnames or ())
        except (UnicodeDecodeError, csv.Error) as error:
            raise ValueError(f"the behavior CSV must be UTF-8 text: {error}") from error
        if fields != CSV_FIELDS:
            found = ",".join(fields) or "an empty file"
            raise ValueError(f"expected CSV header {','.join(CSV_FIELDS)} but found {found}")
        while True:
            try:
                row = next(rows)
            except StopIteration:
                break
            except (UnicodeDecodeError, csv.Error) as error:
                raise ValueError(
                    f"invalid behavior CSV after line {reader.line_num}: "
                    f"save the file as UTF-8 text ({error})"
                ) from error
            try:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError("incomplete or extra fields")
                participant = row["participant"].strip()
                if not all(
                    row[key].strip().isascii() and row[key].strip().isdigit()
                    for key in ("trial", "decision")
                ):
                    raise ValueError("trial and decision must be whole numbers")
                trial, decision = int(row["trial"]), int(row["decision"])
                action, outcome = row["action"], row["outcome"]
                if not participant or trial < 1 or decision not in (1, 2):
                    raise ValueError(
                        "name the participant, number trials from 1 and use decision 1 or 2"
                    )
                if action not in ACTION_CODES:
                    raise ValueError(f"unknown action {action!r}; use {', '.join(ACTION_CODES)}")
                if outcome not in OUTCOME_CODES[action]:
                    raise ValueError(
                        f"outcome {outcome!r} cannot follow {action!r}; "
                        f"use {' or '.join(OUTCOME_CODES[action])}"
                    )
                choice = (ACTION_CODES[action], OUTCOME_CODES[action][outcome])
                decisions = observed.setdefault(participant, {}).setdefault(trial, {})
                if decision in decisions:
                    raise ValueError("duplicate participant, trial and decision")
                decisions[decision] = choice
            except (KeyError, ValueError) as error:
                raise ValueError(
                    f"invalid behavior CSV at line {reader.line_num}: {error}"
                ) from error
    if not observed:
        raise ValueError("behavior CSV contains no decisions")

    histories = {}
    for participant, trials in observed.items():
        if sorted(trials) != list(range(1, len(trials) + 1)):
            gaps = (number for number in range(1, max(trials) + 1) if number not in trials)
            first = ", ".join(map(str, islice(gaps, 5)))
            more = max(trials) - len(trials) - 5
            raise ValueError(
                f"participant {participant!r} needs trials numbered from 1 without gaps; "
                f"missing {first}{f' and {more} more' if more > 0 else ''}"
            )
        history = []
        for trial, decisions in sorted(trials.items()):
            if set(decisions) != {1, 2}:
                raise ValueError(
                    f"participant {participant!r}, trial {trial} needs decisions 1 and 2"
                )
            first, second = decisions[1], decisions[2]
            if second[0] not in SECOND_CHOICES[first[0]]:
                raise ValueError(
                    f"participant {participant!r}, trial {trial} has an inadmissible second "
                    "action: a hint is followed by left or right, and any other first "
                    "action by start"
                )
            history.append({"actions": [first[0], second[0]], "outcomes": [first[1], second[1]]})
        histories[participant] = history
    return histories


def _natural(position: np.ndarray) -> np.ndarray:
    positive = np.exp(position[:2])
    return np.r_[positive, expit(position[2:])]


def _settings(position: np.ndarray) -> dict[str, float]:
    natural = _natural(position)
    return {
        "alpha": float(natural[0]),
        "rs": float(natural[1]),
        "eta": float(natural[2])
        if len(natural) == 3
        else float(load_explore_model().fit_prior_natural[2]),
    }


Z_95 = 1.959964  # two-sided 95% normal quantile; its digits are part of every written interval


def inversion_prior() -> tuple[np.ndarray, float]:
    """Return the model's prior mean in the fitted (log, log, logit) coordinates and its variance."""
    model = load_explore_model()
    alpha, rs, eta = model.fit_prior_natural
    return np.array([np.log(alpha), np.log(rs), np.log(eta / (1 - eta))]), model.fit_prior_variance


@dataclass(frozen=True)
class FitResult:
    """First-level posterior and diagnostics in the transformed coordinates."""

    position: np.ndarray
    covariance: np.ndarray
    log_evidence: float
    log_likelihood: float
    converged: bool
    regularized: bool
    trajectory: tuple[dict, ...]
    inference_mode: str = "reduced-exact-context"
    optimizer: str = "map-laplace"

    @property
    def estimates(self) -> dict[str, float]:
        return _settings(self.position)

    @property
    def interval(self) -> np.ndarray:
        half_width = Z_95 * np.sqrt(np.diag(self.covariance))
        return np.stack(
            [_natural(self.position - half_width), _natural(self.position + half_width)]
        )


def _derivatives(function, point: np.ndarray, step: float) -> tuple[float, np.ndarray]:
    delta = np.eye(len(point)) * step
    value = function(point)
    return value, np.array(
        [(function(point + d) - function(point - d)) / (2 * step) for d in delta]
    )


def _hessian(function, point: np.ndarray) -> np.ndarray:
    step = 0.002
    delta = np.eye(len(point)) * step
    value = function(point)
    matrix = np.zeros((len(point), len(point)))
    for i, a in enumerate(delta):
        matrix[i, i] = (function(point + a) + function(point - a) - 2 * value) / step**2
        for j in range(i):
            b = delta[j]
            cross = function(point + a + b) - function(point + a - b)
            cross -= function(point - a + b) - function(point - a - b)
            matrix[i, j] = matrix[j, i] = cross / (4 * step**2)
    return matrix


def fit_behavior(
    trials: Sequence[dict],
    *,
    estimate_eta: bool = False,
    inference_mode: str = "reduced-exact-context",
    optimizer: str = "map-laplace",
) -> FitResult:
    """Fit action precision and preference, optionally the context learning rate.

    The data term sums the log probabilities of observed choices conditional
    on past outcomes. The Laplace evidence integrates the Gaussian expansion
    of the log joint at the mode and includes the prior's normalization.
    The SPM Newton optimizer can use the same likelihood with the tutorial's
    forward finite differences, curvature bound, and convergence criterion.
    """
    if not trials:
        raise ValueError("fitting requires at least one trial")
    if optimizer not in {"map-laplace", "spm-newton"}:
        raise ValueError(f"unknown fitting optimizer {optimizer!r}")
    prior, variance = inversion_prior()
    prior = prior[: 3 if estimate_eta else 2]
    evaluated = {}
    weights_by_parameters = {}
    if inference_mode == "spm-publication":
        observed_actions = np.array([trial["actions"] for trial in trials], dtype=int)[..., None]

    def likelihood(position):
        key = tuple(position)
        if key not in evaluated:
            settings = _settings(position)
            if inference_mode == "spm-publication":
                # In SPM precision only transforms pooled action mass. The latent
                # inference depends on RS and eta, so alpha-only differences reuse it.
                weights_key = tuple(position[1:])
                if weights_key not in weights_by_parameters:
                    weights_by_parameters[weights_key] = replay_explore(
                        trials,
                        inference_mode=inference_mode,
                        return_action_log_weights=True,
                        **settings,
                    )
                log_probabilities = log_softmax(
                    settings["alpha"] * weights_by_parameters[weights_key], axis=-1
                )
                selected = np.take_along_axis(log_probabilities, observed_actions, axis=-1)[..., 0]
                scores = np.log(np.exp(selected) + np.finfo(float).eps)
                evaluated[key] = float(sum(sum(row) for row in scores))
            else:
                evaluated[key] = float(
                    replay_explore(trials, inference_mode=inference_mode, **settings)
                )
        return evaluated[key]

    def loss(position):
        delta = position - prior
        return 0.5 * (delta @ delta) / variance - likelihood(position)

    if optimizer == "spm-newton":
        result = fit_spm_laplace(likelihood, prior, variance)
        trajectory = tuple(
            {
                "iteration": iteration,
                "transformed_position": evaluation["position"],
                **_settings(evaluation["position"]),
                **{key: value for key, value in evaluation.items() if key != "position"},
            }
            for iteration, evaluation in enumerate(result.evaluations)
        )
        return FitResult(
            result.position,
            result.covariance,
            result.evidence,
            result.likelihood,
            result.converged,
            result.regularized,
            trajectory,
            inference_mode,
            optimizer,
        )

    history = []

    def retain(position):
        history.append(
            {
                "iteration": len(history),
                **_settings(position),
                "log_joint_kernel": -float(loss(position)),
                "log_likelihood": likelihood(position),
            }
        )

    retain(prior)
    result = minimize(
        lambda position: _derivatives(loss, position, 0.0002),
        prior,
        method="L-BFGS-B",
        jac=True,
        bounds=[(center - 8, center + 8) for center in prior],
        callback=retain,
        options={"maxiter": 45, "ftol": 1e-9, "gtol": 2e-4},
    )
    if _settings(result.x) != {key: history[-1][key] for key in PARAMETERS}:
        retain(result.x)
    curvature, basis = np.linalg.eigh(_hessian(loss, result.x))
    regularized = bool(np.any(curvature < 1e-5))
    curvature = np.maximum(curvature, 1e-5)
    covariance = (basis / curvature) @ basis.T
    log_evidence = -loss(result.x) - 0.5 * np.log(curvature * variance).sum()
    return FitResult(
        result.x,
        covariance,
        float(log_evidence),
        likelihood(result.x),
        bool(result.success),
        regularized,
        tuple(history),
        inference_mode,
    )


def posterior_predictive(trials: Sequence[dict], fit: FitResult) -> np.ndarray:
    """Return probabilities of the observed choices averaged over the fit.

    Equal weights at the 2p spherical-radial cubature points integrate the
    Gaussian approximation in p dimensions. This is an in-sample check of
    the full choice sequence conditioned on its observation history.
    """
    width = len(fit.position)
    axes = np.sqrt(width) * np.linalg.cholesky(fit.covariance).T
    points = fit.position + np.concatenate([axes, -axes])
    probabilities = [
        replay_explore(
            trials,
            return_probabilities=True,
            inference_mode=fit.inference_mode,
            **_settings(point),
        )
        for point in points
    ]
    return np.asarray(probabilities, dtype=float).mean(axis=0)


COMPARISON_UPDATES = 1000


def compare_models(log_evidence: np.ndarray, *, spm: bool = False) -> dict:
    """Compare two candidate models with a random-effects Dirichlet model.

    Rows pair both log evidences for the same participant. The protected
    exceedance probability mixes ordinary exceedance with the null model of
    equal frequencies, using the Bayesian omnibus risk as its weight. The SPM
    profile applies its stopping criterion and retains the last responsibilities.
    """
    evidence = np.asarray(log_evidence, dtype=float)
    if evidence.ndim != 2 or evidence.shape[1] != 2 or len(evidence) == 0:
        raise ValueError("expected nonempty paired log evidences for two models")
    if not np.isfinite(evidence).all():
        raise ValueError("log evidences must be finite")
    counts = np.ones(2)
    for _ in range(COMPARISON_UPDATES):
        elog = digamma(counts) - digamma(counts.sum())
        responsibilities = softmax(evidence + elog, axis=1)
        new_counts = 1 + responsibilities.sum(axis=0)
        change = new_counts - counts
        counts = new_counts
        converged = np.linalg.norm(change) <= 1e-3 if spm else np.max(np.abs(change)) < 1e-10
        if converged:
            break
    else:
        raise RuntimeError(f"model comparison did not converge within {COMPARISON_UPDATES} updates")
    elog = digamma(counts) - digamma(counts.sum())
    if not spm:
        responsibilities = softmax(evidence + elog, axis=1)
    dirichlet_kl = gammaln(counts.sum()) - gammaln(counts).sum() + ((counts - 1) * elog).sum()
    free_energy = (
        responsibilities * (evidence + elog) - xlogy(responsibilities, responsibilities)
    ).sum()
    free_energy -= dirichlet_kl
    equal_frequency_evidence = (logsumexp(evidence, axis=1) - np.log(2)).sum()
    omnibus_risk = float(expit(equal_frequency_evidence - free_energy))
    second = float(betainc(counts[0], counts[1], 0.5))
    exceedance = np.array([1 - second, second])
    return {
        "expected_frequencies": (counts / counts.sum()).tolist(),
        "exceedance": exceedance.tolist(),
        "protected_exceedance": ((1 - omnibus_risk) * exceedance + omnibus_risk / 2).tolist(),
        "omnibus_risk": omnibus_risk,
        "responsibilities": responsibilities.tolist(),
    }


def group_effects(fits: Sequence[FitResult], design: np.ndarray) -> dict:
    """Fit full and reduced Gaussian PEB models of subject-level parameters.

    Subject Laplace posteriors are divided by their common first-level prior
    in canonical coordinates. Local negative curvature directions cannot
    represent a Gaussian likelihood and are omitted before group estimation.
    We learn a shared random-effects variance under the full model, then
    compare all intercept/group/age coefficient subsets at that variance.
    Group coefficients use log or logit coordinates and are prior-centered.
    """
    design = np.asarray(design, dtype=float)
    if design.shape != (len(fits), 3) or not fits:
        raise ValueError("group design must have intercept, group and age for each fit")
    site_precision = []
    site_score = []
    prior, prior_variance = inversion_prior()
    for fit in fits:
        first_level = np.linalg.inv(fit.covariance)
        values, directions = np.linalg.eigh(first_level - np.eye(3) / prior_variance)
        informative = values > 1e-8
        basis = directions[:, informative]
        site_precision.append((basis * values[informative]) @ basis.T)
        site_score.append(basis @ (basis.T @ (first_level @ (fit.position - prior))))
    subject_design = [np.kron(row, np.eye(3)) for row in design]

    def information(variance):
        precision = np.eye(9)
        score = np.zeros(9)
        constant = 0.0
        for site, message, predictors in zip(site_precision, site_score, subject_design):
            noise = np.eye(3) + variance * site
            weighted_message = solve(noise, message, assume_a="pos")
            precision += predictors.T @ solve(noise, site, assume_a="pos") @ predictors
            score += predictors.T @ weighted_message
            constant += 0.5 * (
                variance * (message @ weighted_message) - np.linalg.slogdet(noise)[1]
            )
        return precision, score, constant

    def reduce_model(stats, active):
        precision, score, constant = stats
        precision = precision[np.ix_(active, active)]
        score = score[active]
        covariance = solve(precision, np.eye(len(active)), assume_a="pos")
        mean = covariance @ score
        evidence = constant + 0.5 * (score @ mean - np.linalg.slogdet(precision)[1])
        return float(evidence), mean, covariance

    full = np.arange(9)
    log_variance_prior = np.log(prior_variance / 16)

    def profile(log_variance):
        evidence, _, _ = reduce_model(information(np.exp(log_variance)), full)
        return -evidence + 8 * (log_variance - log_variance_prior) ** 2

    estimate = minimize_scalar(
        profile, method="bounded", bounds=(log_variance_prior - 3, log_variance_prior + 3)
    )
    variance = float(np.exp(estimate.x))
    stats = information(variance)
    full_fit = reduce_model(stats, full)
    masks = [np.flatnonzero(mask) for mask in product((False, True), repeat=9)]
    reduced = [(reduce_model(stats, active), active) for active in masks]
    reduced_fit, active = max(reduced, key=lambda item: item[0][0])

    def serialize(model, keep):
        evidence, mean, covariance = model
        effect = np.zeros(9)
        interval = np.zeros(9)
        effect[keep] = mean
        interval[keep] = Z_95 * np.sqrt(np.diag(covariance))
        return {
            "mean": effect.reshape(3, 3).tolist(),
            "half_width": interval.reshape(3, 3).tolist(),
            "active": np.isin(full, keep).reshape(3, 3).tolist(),
            "relative_log_evidence": evidence - full_fit[0],
        }

    return {
        "effects": ["intercept", "group", "age"],
        "parameters": list(PARAMETERS),
        "between_subject_variance": variance,
        "full": serialize(full_fit, full),
        "reduced": serialize(reduced_fit, active),
    }


def run_fitting(seed: int, *, inference_mode: str = "reduced-exact-context") -> dict:
    """Run the GNN-declared reversal fitting and two six-person cohorts."""
    model_spec = load_explore_model()
    rng = np.random.default_rng(seed)
    replicated_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    trace = []
    summary = []
    recovery = []
    evidence = []
    group_fits = []
    group_rows = []

    def simulate(settings, condition: int, generator=rng):
        scenario = model_spec.scenarios[condition]
        return simulate_explore(
            int(generator.integers(0, 2**32)),
            n_trials=scenario.trials,
            reversal_after=scenario.reversal_after or None,
            inference_mode=inference_mode,
            **settings,
        )["trials"]

    def fit_and_record(trials, participant, generating_model, model, truth):
        fit = fit_behavior(trials, estimate_eta=(model == 3), inference_mode=inference_mode)
        predictions = posterior_predictive(trials, fit)
        replicated = simulate(fit.estimates, 4 if participant == "demo" else 5, replicated_rng)
        for row in fit.trajectory:
            trace.append(
                {
                    "kind": "optimization",
                    "participant": participant,
                    "generating_model": generating_model,
                    "model": model,
                    **row,
                }
            )
        for trial, (history, probability) in enumerate(zip(trials, predictions), 1):
            for decision, (action, outcome, chance) in enumerate(
                zip(history["actions"], history["outcomes"], probability), 1
            ):
                trace.append(
                    {
                        "kind": "prediction",
                        "participant": participant,
                        "generating_model": generating_model,
                        "model": model,
                        "trial": trial,
                        "decision": decision,
                        "action": int(action),
                        "outcome": int(outcome),
                        "observed_action_probability": float(chance),
                    }
                )
        for trial, history in enumerate(replicated, 1):
            for decision, (action, outcome, chance) in enumerate(
                zip(history["actions"], history["outcomes"], history["probabilities"]), 1
            ):
                trace.append(
                    {
                        "kind": "fitted_simulation",
                        "participant": participant,
                        "generating_model": generating_model,
                        "model": model,
                        "trial": trial,
                        "decision": decision,
                        "action": int(action),
                        "outcome": int(outcome),
                        "simulated_action_probability": float(chance),
                        "simulated_context": int(history["context"]),
                    }
                )
        summary.append(
            {
                "kind": "participant_fit",
                "participant": participant,
                "generating_model": generating_model,
                "model": model,
                "truth": truth,
                "estimate": fit.estimates,
                "interval": fit.interval.tolist(),
                "covariance": fit.covariance.tolist(),
                "log_evidence": fit.log_evidence,
                "log_likelihood": fit.log_likelihood,
                "mean_observed_action_probability": float(predictions.mean()),
                "predictive_log_score": float(np.log(np.maximum(predictions, 1e-300)).sum()),
                "converged": fit.converged,
                "curvature_regularized": fit.regularized,
            }
        )
        return fit

    known = {
        name: float(value) for name, value in zip(PARAMETERS, model_spec.fit_truth, strict=True)
    }
    demonstration = fit_and_record(simulate(known, 4), "demo", 2, 2, known)
    for generating_model in (2, 3):
        for index, (group_index, alpha) in enumerate(product(range(2), model_spec.fit_alpha), 1):
            rs = float(model_spec.fit_risk[group_index])
            eta = (
                model_spec.fit_prior_natural[2]
                if generating_model == 2
                else model_spec.fit_eta[group_index]
            )
            truth = {"alpha": float(alpha), "rs": rs, "eta": float(eta)}
            participant = f"gen{generating_model}-{index:02}"
            trials = simulate(truth, 5)
            paired = [
                fit_and_record(trials, participant, generating_model, model, truth)
                for model in (2, 3)
            ]
            evidence.append([fit.log_evidence for fit in paired])
            matched = paired[generating_model - 2]
            for parameter in PARAMETERS[:generating_model]:
                recovery.append(
                    {
                        "kind": "recovery",
                        "participant": participant,
                        "model": generating_model,
                        "parameter": parameter,
                        "true": truth[parameter],
                        "estimate": matched.estimates[parameter],
                    }
                )
            if generating_model == 3:
                group_fits.append(matched)
                group_rows.append([1, group_index, float(rng.normal(30, 5))])
    design = np.array(group_rows)
    design[:, 1:] -= design[:, 1:].mean(axis=0)
    group = group_effects(group_fits, design)
    for participant, row in zip((f"gen3-{i:02}" for i in range(1, 7)), design):
        summary.append(
            {
                "kind": "group_design",
                "participant": participant,
                "group_centered": float(row[1]),
                "age_centered": float(row[2]),
            }
        )
    comparison = compare_models(np.array(evidence))
    for cohort, scores in (
        ("all", evidence),
        ("generated_by_2", evidence[:6]),
        ("generated_by_3", evidence[6:]),
    ):
        summary.append(
            {
                "kind": "random_effects_model_comparison",
                "cohort": cohort,
                "models": [2, 3],
                **(comparison if cohort == "all" else compare_models(np.array(scores))),
            }
        )
    summary.extend(recovery)
    for model in (2, 3):
        for parameter in PARAMETERS[:model]:
            selected = [
                row for row in recovery if row["model"] == model and row["parameter"] == parameter
            ]
            truth = np.array([row["true"] for row in selected])
            inferred = np.array([row["estimate"] for row in selected])
            statistic = pearsonr(truth, inferred) if np.ptp(inferred) else None
            summary.append(
                {
                    "kind": "recoverability",
                    "model": model,
                    "parameter": parameter,
                    "r": float(statistic.statistic) if statistic is not None else None,
                    "p": float(statistic.pvalue) if statistic is not None else None,
                    "rmse": float(np.sqrt(np.mean((truth - inferred) ** 2))),
                }
            )
    summary.append({"kind": "group_effects", **group})
    return {
        "trace": trace,
        "summary": summary,
        "inference_mode": inference_mode,
        "prior_parameters": model_spec.fit_prior_natural.tolist(),
        "gnn_source": ["models/explore_exploit.md"],
        "demonstration": demonstration,
        "known": known,
        "recovery": recovery,
        "comparison": comparison,
        "group": group,
    }
