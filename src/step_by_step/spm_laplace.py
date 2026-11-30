"""Variational Laplace with the tutorial's SPM12 Newton update conventions."""

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LaplacePosterior:
    position: np.ndarray
    covariance: np.ndarray
    evidence: float
    likelihood: float
    converged: bool
    regularized: bool
    evaluations: tuple[dict, ...]


def _forward_curvature(log_likelihood, position, step):
    """Evaluate the first and second forward differences on the same expansion point."""
    increments = np.eye(len(position)) * step
    base = log_likelihood(position)
    levels = np.array([log_likelihood(position + increment) for increment in increments])
    curvature = np.empty((len(position), len(position)))
    for i, increment in enumerate(increments):
        for j, second in enumerate(increments[: i + 1]):
            combined = log_likelihood(position + increment + second)
            curvature[i, j] = curvature[j, i] = (
                (combined - levels[i]) - (levels[j] - base)
            ) / step**2
    return base, (levels - base) / step, curvature


def _continuous_newton_step(gradient, curvature, log_step):
    """Integrate the local linear gradient field for the regularized Newton step."""
    rates, basis = np.linalg.eigh(curvature)
    # The source log determinant keeps positive diagonal terms when the Hessian
    # is diagonal. An entirely negative diagonal consequently has log volume 0.
    off_diagonal = curvature - np.diag(np.diag(curvature))
    log_volume = 0 if not np.any(off_diagonal) else np.log(-rates).sum()
    duration = np.exp(log_step - log_volume / len(rates))
    return basis @ (np.expm1(duration * rates) / rates * (basis.T @ gradient))


def fit_spm_laplace(log_likelihood, prior, variance, *, max_iterations=128) -> LaplacePosterior:
    """Fit a full-rank isotropic Gaussian prior in log/logit coordinates."""
    prior = np.asarray(prior, dtype=float)
    if (
        prior.ndim != 1
        or not prior.size
        or not np.isfinite(prior).all()
        or not np.isfinite(variance)
        or variance <= 0
        or max_iterations < 1
    ):
        raise ValueError("SPM Newton fitting requires finite priors and positive variance")
    prior_precision = np.eye(prior.size) / variance
    offset = np.zeros_like(prior)
    log_step = -4.0
    stable = deque([False] * 4, maxlen=4)
    evaluations = []
    best = None
    for iteration in range(max_iterations):
        position = prior + offset
        likelihood, gradient, likelihood_hessian = _forward_curvature(
            log_likelihood, position, np.exp(-8)
        )
        eigenvalues, eigenvectors = np.linalg.eigh(likelihood_hessian)
        bounded = (eigenvectors * np.minimum(eigenvalues, 0)) @ eigenvectors.T
        covariance = np.linalg.inv(prior_precision - bounded)
        log_joint = likelihood - (offset @ prior_precision @ offset) / 2
        evidence = log_joint + np.linalg.slogdet(prior_precision @ covariance)[1] / 2
        accept = best is None or evidence > best[2] or iteration < 7
        evaluations.append(
            {
                "position": position.copy(),
                "log_likelihood": float(likelihood),
                "log_joint_kernel": float(log_joint),
                "log_evidence": float(evidence),
                "covariance": covariance.copy(),
                "accepted": bool(accept),
            }
        )
        if accept:
            best = (
                offset.copy(),
                covariance,
                float(evidence),
                float(likelihood),
                bool(np.any(eigenvalues > 0)),
            )
            posterior_gradient = gradient - prior_precision @ offset
            posterior_hessian = bounded - prior_precision
            log_step = min(log_step + 0.5, 4)
        else:
            offset = best[0].copy()
            log_step = min(log_step - 2, -4)
        step = _continuous_newton_step(posterior_gradient, posterior_hessian, log_step)
        offset += step
        stable.append(float(posterior_gradient @ step) < 0.1)
        if all(stable):
            break
    return LaplacePosterior(
        prior + best[0], best[1], best[2], best[3], all(stable), best[4], tuple(evaluations)
    )
