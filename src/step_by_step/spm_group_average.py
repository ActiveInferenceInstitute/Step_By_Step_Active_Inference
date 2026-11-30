"""Sample reduced PEB models with the SPM12 group averaging convention."""

from collections.abc import Sequence
from math import prod

import numpy as np


def _symmetric_eigensystem(covariance):
    """Use the symmetric covariance even when the calculation leaves roundoff."""
    return np.linalg.eigh((covariance + covariance.T) / 2)


def _sampling_factors(covariances, reference_spectra, align_reference_draws):
    factors, gaussian_widths, analytic_covariances = [], [], []
    for index, covariance in enumerate(covariances):
        native_values, native_vectors = _symmetric_eigensystem(covariance)
        native_support = native_values >= 0
        native_vectors = native_vectors[:, native_support]
        native_factor = native_vectors * np.sqrt(native_values[native_support])
        analytic_covariances.append(native_factor @ native_factor.T)
        if reference_spectra is None:
            factors.append(native_factor)
            gaussian_widths.append(native_factor.shape[1])
            continue

        reference = reference_spectra[index]
        reference_values = np.asarray(reference["eigenvalues"], dtype=float)
        reference_vectors = np.asarray(reference["eigenvectors"], dtype=float)
        if (
            reference_values.shape != (len(covariance),)
            or reference_vectors.shape != covariance.shape
            or not np.isfinite(reference_values).all()
            or not np.isfinite(reference_vectors).all()
        ):
            raise ValueError(f"invalid archived eigensystem for reduced model {index + 1}")
        reconstructed = (reference_vectors * reference_values) @ reference_vectors.T
        if not np.allclose(reconstructed, covariance, atol=1e-8, rtol=1e-7):
            raise ValueError(f"archived eigensystem does not reconstruct reduced model {index + 1}")

        # The source sampling rule drops negative eigenvalues and consumes a
        # normal coordinate for every retained zero eigenvalue.
        retained = reference_values >= 0
        reference_vectors = reference_vectors[:, retained]
        if align_reference_draws:
            # Rotate the recorded standard normal coordinates before applying
            # the native spectral factor. Source eigenvalue magnitudes do not
            # contribute to this draw.
            alignment = native_vectors.T @ reference_vectors
            factors.append(native_factor @ alignment)
        else:
            factors.append(reference_vectors * np.sqrt(reference_values[retained]))
        gaussian_widths.append(int(retained.sum()))
    return factors, np.array(gaussian_widths), np.stack(analytic_covariances)


def average_spm_models(
    averaging_models: Sequence[dict],
    *,
    samples: int = 1000,
    seed: int | None = None,
    uniform_draws=None,
    normal_draws=None,
    reference_spectra: Sequence[dict] | None = None,
    align_reference_draws: bool = False,
) -> dict:
    """Average one group's reduced models in their original candidate order.

    Each model has a coefficient mean, its full covariance, and a log evidence.
    Means with two axes use effect by parameter order. The covariance uses the
    same mean flattened in row-major order, which is equivalent to vectorizing
    the transposed MATLAB matrix in column-major order.

    A replay consumes one uniform per sample and a flat Gaussian tape in source
    call order. The optional source eigensystems bind eigenvector orientation and
    rank-deficient slot consumption. Aligning draws projects the recorded normal
    coordinates onto the native basis before applying the native variances.
    """
    if not averaging_models:
        raise ValueError("at least one reduced model is required")
    if not isinstance(samples, (int, np.integer)) or samples < 1:
        raise ValueError("samples must be a positive integer")
    samples = int(samples)
    replay = uniform_draws is not None
    if replay != (normal_draws is not None):
        raise ValueError("supply both uniform and normal draws for a reference replay")
    if reference_spectra is not None and len(reference_spectra) != len(averaging_models):
        raise ValueError("one eigensystem is required for each reduced model")
    if align_reference_draws and (reference_spectra is None or not replay):
        raise ValueError("alignment requires reference eigensystems and a shared draw tape")

    mean_shape = np.shape(averaging_models[0]["mean"])
    width = prod(mean_shape)
    if not mean_shape or not width:
        raise ValueError("reduced models must have at least one coefficient")
    means, covariances, log_evidences = [], [], []
    for model in averaging_models:
        mean = np.asarray(model["mean"], dtype=float)
        covariance = np.asarray(model["covariance"], dtype=float)
        if (
            mean.shape != mean_shape
            or covariance.shape != (width, width)
            or not np.isfinite(mean).all()
            or not np.isfinite(covariance).all()
            or not np.allclose(covariance, covariance.T, atol=1e-10, rtol=1e-9)
            or not np.isfinite(model["log_evidence"])
        ):
            raise ValueError("reduced means, covariances, and evidences must be compatible")
        means.append(mean.reshape(-1))
        covariances.append(covariance)
        log_evidences.append(float(model["log_evidence"]))
    model_means = np.stack(means)
    relative_evidence = np.asarray(log_evidences) - max(log_evidences)
    unnormalized_weights = np.exp(relative_evidence)
    eligible = np.flatnonzero(unnormalized_weights > 0)
    probabilities = unnormalized_weights / unnormalized_weights.sum()
    eligible_probabilities = probabilities[eligible]
    cumulative = np.cumsum(eligible_probabilities / eligible_probabilities.sum())
    factors, gaussian_widths, analytic_covariances = _sampling_factors(
        covariances, reference_spectra, align_reference_draws
    )

    if replay:
        uniforms = np.asarray(uniform_draws, dtype=float)
        normals = np.asarray(normal_draws, dtype=float)
        if (
            uniforms.shape != (samples,)
            or not np.isfinite(uniforms).all()
            or np.any((uniforms <= 0) | (uniforms >= 1))
        ):
            raise ValueError("supply one uniform draw strictly between zero and one per sample")
        if normals.ndim != 1 or not np.isfinite(normals).all():
            raise ValueError("the Gaussian draw tape must be a finite flat array")
    else:
        rng = np.random.default_rng(seed)

    draws = np.empty((samples, width))
    selected = np.empty(samples, dtype=int)
    consumed_normals = 0
    for index in range(samples):
        uniform = uniforms[index] if replay else rng.random()
        # spm_multrnd uses a strict comparison against the preceding cumulative
        # boundary. An equality therefore belongs to the lower-index model.
        interval = np.searchsorted(cumulative, uniform, side="left")
        if interval == len(eligible):
            raise ValueError("a uniform draw exceeded the cumulative model probability")
        model = eligible[interval]
        count = int(gaussian_widths[model])
        if replay:
            normal = normals[consumed_normals : consumed_normals + count]
            if len(normal) != count:
                raise ValueError("the Gaussian draw tape ended inside a posterior sample")
        else:
            normal = rng.standard_normal(count)
        selected[index] = model
        draws[index] = model_means[model] + factors[model] @ normal
        consumed_normals += count

    if replay and consumed_normals != len(normals):
        raise ValueError("the Gaussian draw tape contains unused draws")

    sample_sd = draws.std(axis=0, ddof=int(samples > 1)).reshape(mean_shape)
    mixture_mean = probabilities @ model_means
    centered = model_means - mixture_mean
    mixture_covariance = np.einsum(
        "m,mij->ij", probabilities, analytic_covariances
    ) + centered.T @ (probabilities[:, None] * centered)
    return {
        "mean": draws.mean(axis=0).reshape(mean_shape),
        "standard_deviation": sample_sd,
        "variance": sample_sd**2,
        "draws": draws.reshape((samples, *mean_shape)),
        "model_indices": selected,
        "model_probabilities": probabilities,
        "model_relative_log_evidence": relative_evidence,
        "model_unnormalized_weights": unnormalized_weights,
        "eligible_models": eligible,
        "analytic_mean": mixture_mean.reshape(mean_shape),
        "analytic_covariance": mixture_covariance,
        "uniform_draws_used": samples,
        "normal_draws_used": consumed_normals,
        "normal_draw_counts": gaussian_widths[selected],
        "basis": (
            "native-aligned"
            if align_reference_draws
            else "reference"
            if reference_spectra is not None
            else "native"
        ),
    }
