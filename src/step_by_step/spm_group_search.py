"""SPM12 Gaussian group model search with zero-mean, zero-variance reductions."""

from functools import lru_cache
from itertools import product

import numpy as np
from scipy.linalg import inv, svd
from scipy.special import softmax

SEARCH_FLOOR = np.exp(-16)
POSTERIOR_FLOOR = 1e-8
PRIOR_SUPPORT = 1e-6
SUBSET_LIMIT = 8


def search_spm_bmr(fit, *, stable_averaging_evidence=True):
    """Search reduced group priors in the order used by SPM12.

    The input has the posterior and prior arrays returned by `fit_spm_peb`.
    All flattened coefficient indices are zero based and effect major. In
    `keep_masks`, a true entry retains a coefficient. In `drop_masks`, a true
    entry removes the corresponding coefficient in `candidate_indices`.
    The averaging models preserve the final candidate order, including
    repeated masks left by pruning.
    Set stable_averaging_evidence=False to compare with SPM's literal
    precision-product determinant in the original controlled fixtures.
    """
    shape, mean, covariance, prior, prior_covariance = _fit_arrays(fit)
    basis = _prior_basis(prior_covariance)
    projected_mean = basis.T @ mean
    projected_covariance = basis.T @ covariance @ basis
    projected_prior = basis.T @ prior
    projected_prior_covariance = basis.T @ prior_covariance @ basis
    prior_diagonal = np.diag(prior_covariance)
    regular = prior_diagonal[prior_diagonal < 1024]
    cutoff = regular.mean() / 1024 if regular.size else 0
    retained = prior_diagonal > cutoff
    steps = []

    @lru_cache(maxsize=2048)
    def score(keep):
        projector = basis.T @ (np.asarray(keep)[:, None] * basis)
        reduced_mean = projector @ projected_prior
        reduced_covariance = projector @ projected_prior_covariance @ projector
        changed = (reduced_mean != projected_prior) | np.any(
            reduced_covariance != projected_prior_covariance, axis=1
        )
        supported = np.diag(projected_prior_covariance) > SEARCH_FLOOR
        selected = supported & changed if changed.any() else supported
        kernel = np.ix_(selected, selected)
        return _gaussian_reduction(
            projected_mean[selected],
            projected_covariance[kernel],
            projected_prior[selected],
            projected_prior_covariance[kernel],
            reduced_mean[selected],
            reduced_covariance[kernel],
            SEARCH_FLOOR,
        )[0]

    while True:
        keep_before = retained
        free = np.flatnonzero(retained)
        if not free.size:
            raise ValueError("The SPM reduction search has no free coefficients")
        screen_limit = int(max(free.size / 4, SUBSET_LIMIT))
        greedy = free.size > screen_limit
        screened = None
        if greedy:
            singles = np.broadcast_to(retained, (free.size, retained.size)).copy()
            singles[np.arange(free.size), free] = False
            screened = np.asarray([score(tuple(mask)) for mask in singles])
            candidates = free[np.argsort(-screened, kind="stable")[:screen_limit]]
        else:
            candidates = free

        endpoint_indices = candidates
        endpoints = np.broadcast_to(retained, (2, retained.size)).copy()
        endpoints[0, candidates] = False
        endpoint_evidence = np.asarray([score(tuple(mask)) for mask in endpoints])
        skip_subsets = bool(greedy and endpoint_evidence[0] - endpoint_evidence[1] > screen_limit)
        if skip_subsets:
            keep_masks = endpoints
            drop_masks = np.broadcast_to([[True], [False]], (2, candidates.size)).copy()
            log_evidence = endpoint_evidence
        else:
            candidates = candidates[:SUBSET_LIMIT]
            drop_masks = np.asarray(list(product((True, False), repeat=candidates.size)))
            keep_masks = np.broadcast_to(retained, (len(drop_masks), retained.size)).copy()
            keep_masks[:, candidates] = ~drop_masks
            log_evidence = np.asarray([score(tuple(mask)) for mask in keep_masks])
        posterior = softmax(log_evidence)
        selected = int(np.argmax(posterior))
        retained = keep_masks[selected].copy()
        steps.append(
            {
                "keep_before": keep_before,
                "free_indices": free,
                "screened_log_evidence": screened,
                "candidate_indices": candidates,
                "endpoint_log_evidence": endpoint_evidence,
                "endpoint_indices": endpoint_indices,
                "keep_masks": keep_masks,
                "drop_masks": drop_masks,
                "log_evidence": log_evidence,
                "posterior": posterior,
                "selected_index": selected,
                "skipped_subsets": skip_subsets,
            }
        )
        if not greedy or not drop_masks[selected].any():
            break

    inclusion = retained.astype(float)
    inclusion[candidates] = (~drop_masks).T @ posterior
    averaging_indices = np.flatnonzero(log_evidence > log_evidence.max() - 8)
    averaging_models = []
    for index in averaging_indices:
        # Scoring uses the prior before the winning prune. Averaging starts
        # from the winner's retained coefficients, as in the source routine.
        keep = retained & keep_masks[index]
        fixed_mean = prior * keep
        reduced_covariance = prior_covariance * np.outer(keep, keep)
        evidence, expectation, conditional_covariance = _gaussian_reduction(
            projected_mean,
            projected_covariance,
            projected_prior,
            projected_prior_covariance,
            basis.T @ fixed_mean,
            basis.T @ reduced_covariance @ basis,
            POSTERIOR_FLOOR,
            factorized_volume=stable_averaging_evidence,
        )
        averaging_models.append(
            {
                "keep": keep,
                "mean": (fixed_mean + basis @ (expectation - basis.T @ fixed_mean)).reshape(shape),
                "covariance": basis @ conditional_covariance @ basis.T,
                "log_evidence": evidence,
            }
        )
    return {
        "candidate_indices": candidates,
        "keep_masks": keep_masks,
        "drop_masks": drop_masks,
        "log_evidence": log_evidence,
        "posterior": posterior,
        "selected_keep": retained,
        "inclusion_probability": inclusion.reshape(shape),
        "steps": steps,
        "averaging_candidate_indices": averaging_indices,
        "averaging_models": averaging_models,
    }


def _fit_arrays(fit):
    mean = np.asarray(fit["mean"], dtype=float)
    prior = np.asarray(fit["prior_mean"], dtype=float).ravel()
    covariance = np.asarray(fit["covariance"], dtype=float)
    prior_covariance = np.asarray(fit["prior_covariance"], dtype=float)
    if (
        mean.ndim not in (1, 2)
        or mean.size != prior.size
        or not mean.size
        or any(matrix.shape != (mean.size, mean.size) for matrix in (covariance, prior_covariance))
        or not all(np.isfinite(item).all() for item in (mean, prior, covariance, prior_covariance))
    ):
        raise ValueError("Group posterior and prior must have finite, aligned coefficient axes")
    for matrix in (covariance, prior_covariance):
        if not np.allclose(matrix, matrix.T) or np.linalg.eigvalsh(matrix)[0] < -1e-12:
            raise ValueError("Gaussian group covariances must be symmetric and nonnegative")
    return mean.shape, mean.ravel(), covariance, prior, prior_covariance


def _prior_basis(covariance):
    present = np.any(covariance, axis=1)
    subspace = covariance[np.ix_(present, present)]
    if not subspace.size:
        raise ValueError("The group prior has no supported coefficient directions")
    diagonal = np.diag(subspace)
    if np.any(subspace != np.diag(diagonal)):
        basis, magnitudes, _ = svd(subspace, lapack_driver="gesvd")
    else:
        order = np.argsort(-diagonal, kind="stable")
        magnitudes = diagonal[order]
        basis = np.eye(len(diagonal))[:, order]
    supported = magnitudes**2 > PRIOR_SUPPORT * np.mean(magnitudes**2)
    result = np.zeros((len(covariance), supported.sum()))
    result[present] = basis[:, supported]
    return result


def _gaussian_reduction(
    mean, covariance, prior, prior_cov, reduced, reduced_cov, floor, *, factorized_volume=False
):
    """Integrate the canonical Gaussian ratio under the new prior."""
    if not mean.size:
        return 0.0, mean, covariance
    diagonal = np.eye(mean.size) * floor
    old_precision = inv(prior_cov + diagonal)
    new_precision = inv(reduced_cov + diagonal)
    full_precision = inv(covariance + diagonal)
    conditional_covariance = inv(full_precision + new_precision - old_precision + diagonal)
    old_prior_normalizer = inv(old_precision + diagonal)
    natural = full_precision @ mean + new_precision @ reduced - old_precision @ prior
    conditional_mean = conditional_covariance @ natural
    factors = (new_precision, full_precision, conditional_covariance, old_prior_normalizer)
    if factorized_volume:
        # Dropped coefficients can make the product almost singular in floating
        # point. Its positive-definite factors retain the same determinant and
        # keep the small and large variances separate while evaluating it.
        volume = sum(np.linalg.slogdet(factor)[1] for factor in factors)
    else:
        volume = _log_volume(
            new_precision @ full_precision @ conditional_covariance @ old_prior_normalizer
        )
    quadratic = (
        mean @ full_precision @ mean
        + reduced @ new_precision @ reduced
        - prior @ old_precision @ prior
        - natural @ conditional_mean
    )
    return float((volume - quadratic) / 2), conditional_mean, conditional_covariance


def _log_volume(matrix):
    """Use the source determinant convention for covariance products."""
    nonzero_diagonal = np.diag(matrix) != 0
    matrix = matrix[np.ix_(nonzero_diagonal, nonzero_diagonal)]
    values = np.diag(matrix)
    if np.any(matrix != np.diag(values)):
        if np.max(np.abs(matrix - matrix.T)) <= 1e-16:
            try:
                return 2 * np.log(np.diag(np.linalg.cholesky(matrix))).sum()
            except np.linalg.LinAlgError:
                pass  # not positive definite: use the singular values below, as SPM does
        values = svd(matrix, compute_uv=False, lapack_driver="gesvd")
    valid = (values > 1e-16) & (values < 1e16)
    return np.log(values[valid]).sum()
