"""Full-rank Gaussian group fitting with the tutorial's SPM PEB settings.

The within-subject design is the identity and the group fit has one
log-precision component per parameter (SPM's Q="all"). Each subject
has the same first-level Gaussian prior.
"""

import numpy as np
from scipy.linalg import expm

REDUCTION_FLOOR = 1e-8
HYPERPRECISION = 16.0
POSTERIOR_SHRINKAGE = 16.0  # the literal divisor spm_dcm_peb applies to each subject posterior
RANDOM_BASELINE_SCALE = 16.0


def _peb_inputs(positions, covariances, design, prior, prior_covariance, log_evidence):
    """Convert and check the first-level posteriors, design and prior; return them with the offset."""
    positions = np.asarray(positions, dtype=float)
    covariances = np.asarray(covariances, dtype=float)
    design = np.asarray(design, dtype=float)
    prior = np.asarray(prior, dtype=float)
    prior_covariance = np.asarray(prior_covariance, dtype=float)
    if positions.ndim != 2 or min(positions.shape) < 1 or len(positions) < 2:
        raise ValueError("PEB requires at least two subject-level posterior vectors")
    subjects, parameters = positions.shape
    if (
        design.ndim != 2
        or design.shape[0] != subjects
        or design.shape[1] < 1
        or not np.allclose(design[:, 0], 1)
        or not np.any(design**2, axis=0).all()
        or prior.shape != (parameters,)
        or prior_covariance.shape != (parameters, parameters)
        or covariances.shape != (subjects, parameters, parameters)
        or not all(
            np.isfinite(x).all() for x in (positions, design, prior, covariances, prior_covariance)
        )
    ):
        raise ValueError("PEB inputs disagree about subject, design, or parameter axes")
    if log_evidence is None:
        evidence_offset = 0.0
    else:
        log_evidence = np.asarray(log_evidence, dtype=float)
        if log_evidence.shape != (subjects,) or not np.isfinite(log_evidence).all():
            raise ValueError("PEB needs one finite log evidence per subject")
        evidence_offset = float(log_evidence.sum())
    for covariance in (prior_covariance, *covariances):
        if not np.allclose(covariance, covariance.T) or np.linalg.eigvalsh(covariance)[0] <= 0:
            raise ValueError("PEB requires symmetric, positive-definite first-level covariances")
    return positions, covariances, design, prior, prior_covariance, evidence_offset


def fit_spm_peb(positions, covariances, design, prior, prior_covariance, *, log_evidence=None):
    """Fit common-prior, full-rank subjects in intercept-first design order.

    Means have dimensions (effect, parameter). Covariance indexes their
    row-major flattening. When supplied, the individual log evidences set
    the absolute free-energy baseline for the group result.
    """
    positions, covariances, design, prior, prior_covariance, evidence_offset = _peb_inputs(
        positions, covariances, design, prior, prior_covariance, log_evidence
    )
    subjects, parameters = positions.shape
    effects = design.shape[1]
    identity = np.eye(parameters)
    prior_precision = np.linalg.inv(prior_covariance)
    coefficient_prior = np.zeros((effects, parameters))
    coefficient_prior[0] = prior
    coefficient_prior = coefficient_prior.ravel()
    design_norms = np.sum(design**2, axis=0) / subjects
    coefficient_precision = np.kron(np.diag(design_norms), prior_precision)
    predictors = np.kron(design, identity).reshape(subjects, parameters, -1)
    shrink = np.linalg.inv(np.linalg.inv(covariances) + prior_precision / POSTERIOR_SHRINKAGE)
    floor = REDUCTION_FLOOR * identity
    subject_precision = np.linalg.inv(shrink + floor)
    site_prior_precision = np.linalg.inv(prior_covariance + floor)
    site_precision = subject_precision - site_prior_precision
    site_score = (
        np.einsum("sij,sj->si", subject_precision, positions) - site_prior_precision @ prior
    )
    site_constant = (
        np.linalg.slogdet(subject_precision)[1]
        - np.linalg.slogdet(site_prior_precision + floor)[1]
        - np.einsum("si,sij,sj->s", positions, subject_precision, positions)
        + prior @ site_prior_precision @ prior
    )
    baseline_precision = prior_precision * RANDOM_BASELINE_SCALE
    coefficient_count = coefficient_prior.size
    prior_logdet = np.linalg.slogdet(coefficient_precision)[1] + parameters * np.log(HYPERPRECISION)
    coefficients = coefficient_prior.copy()
    log_precision = np.zeros(parameters)
    best = None
    damping = -4.0
    for iteration in range(1, 65):
        components = np.exp(log_precision) * np.diag(baseline_precision)
        random_precision = np.exp(-8) * baseline_precision + np.diag(components)
        random_covariance = np.linalg.inv(random_precision)
        group_predictions = predictors @ coefficients
        empirical_precision = np.linalg.inv(random_covariance + floor)
        posterior_precision = site_precision + empirical_precision + floor
        posterior_covariances = np.linalg.inv(posterior_precision)
        posterior_scores = site_score + group_predictions @ empirical_precision.T
        posterior_means = np.einsum("sij,sj->si", posterior_covariances, posterior_scores)
        group_errors = posterior_means - group_predictions

        # Derivatives of the Gaussian evidence for the two group coordinates.
        coefficient_score = -coefficient_precision @ (coefficients - coefficient_prior)
        precision_score = -HYPERPRECISION * log_precision
        coefficient_hessian = -coefficient_precision.copy()
        precision_hessian = -HYPERPRECISION * identity
        cross_hessian = np.zeros((coefficient_count, parameters))
        for predictor, posterior_covariance, error in zip(
            predictors, posterior_covariances, group_errors, strict=True
        ):
            uncertainty = random_covariance - posterior_covariance
            site_h_score = 0.5 * (np.diag(uncertainty) - error**2) * components
            coefficient_score += predictor.T @ random_precision @ error
            precision_score += site_h_score
            effect_curvature = (
                random_precision @ posterior_covariance @ random_precision - random_precision
            )
            coefficient_hessian += predictor.T @ effect_curvature @ predictor
            cross_hessian += (predictor - posterior_covariance @ random_precision @ predictor).T * (
                components * error
            )
            precision_curvature = (
                posterior_covariance**2
                - random_covariance**2
                + 2 * posterior_covariance * np.outer(error, error)
            )
            precision_hessian += (
                np.diag(site_h_score) + 0.5 * np.outer(components, components) * precision_curvature
            )
        gradient = np.concatenate((coefficient_score, precision_score))
        hessian = np.block(
            [[coefficient_hessian, cross_hessian], [cross_hessian.T, precision_hessian]]
        )
        covariance = np.linalg.inv(-coefficient_hessian)
        likelihood = (
            site_constant
            + np.linalg.slogdet(empirical_precision)[1]
            - np.linalg.slogdet(posterior_precision)[1]
            - np.einsum("si,ij,sj->s", group_predictions, empirical_precision, group_predictions)
            + np.einsum("si,si->s", posterior_means, posterior_scores)
        )
        logdet = np.linalg.slogdet(hessian)[1]
        quadratic = coefficients @ coefficient_precision @ coefficients + HYPERPRECISION * (
            log_precision @ log_precision
        )
        free_energy = evidence_offset + 0.5 * (likelihood.sum() - quadratic + prior_logdet - logdet)
        if best is None or free_energy >= best[0]:
            gain = 0 if best is None else free_energy - best[0]
            best = (free_energy, coefficients.copy(), log_precision.copy())
            damping = min(damping + 0.25, 2)
        else:
            damping = max(damping - 1, -4)
            coefficients, log_precision = best[1:]

        # Integrate one locally linearized score step.
        step = _fisher_step(gradient, hessian, damping)
        if np.linalg.norm(step, 1) >= 8:
            hessian[:coefficient_count, coefficient_count:] = 0
            hessian[coefficient_count:, :coefficient_count] = 0
            step = _fisher_step(gradient, hessian, damping)
        coefficients = coefficients + step[:coefficient_count]
        log_precision = log_precision + np.tanh(step[coefficient_count:])
        if iteration > 4 and (damping <= -4 or gain < 1e-4):
            break
    return {
        "mean": coefficients.reshape(effects, parameters),
        "covariance": covariance,
        "prior_mean": coefficient_prior.reshape(effects, parameters),
        "prior_covariance": np.linalg.inv(coefficient_precision),
        "log_precision": log_precision,
        "iterations": iteration,
        "free_energy": float(free_energy),
    }


def _fisher_step(gradient, hessian, damping):
    # The source log determinant uses positive entries for an entirely diagonal
    # matrix, including an empty sum for a negative diagonal Hessian.
    off_diagonal = hessian - np.diag(np.diag(hessian))
    volume = np.linalg.slogdet(hessian)[1] if np.any(off_diagonal) else 0.0
    duration = np.exp(damping - volume / len(gradient))
    augmented = np.zeros((len(gradient) + 1, len(gradient) + 1))
    augmented[1:, 0] = gradient * duration
    augmented[1:, 1:] = hessian * duration
    return expm(augmented)[1:, 0]


def reduce_spm_peb(fit, keep):
    """Score a specified reduction by setting omitted coefficients' priors to zero."""
    mean = fit["mean"].ravel()
    prior_mean = fit["prior_mean"].ravel()
    prior_covariance = fit["prior_covariance"]
    keep = np.asarray(keep)
    if keep.shape != mean.shape or keep.dtype != np.dtype(bool):
        raise ValueError("PEB reduction needs a Boolean mask in effect-major coefficient order")

    floor = REDUCTION_FLOOR * np.eye(len(mean))
    full_precision = np.linalg.inv(fit["covariance"] + floor)
    prior_precision = np.linalg.inv(prior_covariance + floor)
    reduced_prior_mean = prior_mean * keep
    reduced_prior_covariance = prior_covariance * np.outer(keep, keep)
    reduced_precision = np.linalg.inv(reduced_prior_covariance + floor)
    posterior_precision = full_precision + reduced_precision - prior_precision + floor
    covariance = np.linalg.inv(posterior_precision)
    score = (
        full_precision @ mean
        + reduced_precision @ reduced_prior_mean
        - prior_precision @ prior_mean
    )
    posterior_mean = covariance @ score
    logdet = (
        np.linalg.slogdet(reduced_precision)[1]
        + np.linalg.slogdet(full_precision)[1]
        - np.linalg.slogdet(posterior_precision)[1]
        - np.linalg.slogdet(prior_precision + floor)[1]
    )
    quadratic = (
        mean @ full_precision @ mean
        + reduced_prior_mean @ reduced_precision @ reduced_prior_mean
        - prior_mean @ prior_precision @ prior_mean
        - posterior_mean @ score
    )
    return {
        "mean": posterior_mean.reshape(fit["mean"].shape),
        "covariance": covariance,
        "relative_log_evidence": float(0.5 * (logdet - quadratic)),
    }
