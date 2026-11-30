"""Reproduce the author's Figure 17 workflow with the native GNN model."""

from dataclasses import asdict
from itertools import product

import numpy as np
from scipy.special import log_softmax
from scipy.stats import pearsonr

from .factorized_trials import run_explore_mmp
from .fitting import PARAMETERS, compare_models, fit_behavior, inversion_prior
from .gnn_models import figure17_group_settings, load_explore_model
from .spm_group_average import average_spm_models
from .spm_group_search import search_spm_bmr
from .spm_peb import fit_spm_peb

_BMA_EVIDENCE_SOURCES = {"stable": "native-stable", "literal": "archived-spm-literal"}
_STABLE_EVIDENCE_ATOL = 3e-6


def figure17_cases(model):
    """Yield the demonstration and the two cohorts in the author's order."""
    yield "demo", 2, dict(zip(PARAMETERS, map(float, model.fit_truth), strict=True))
    for count in (2, 3):
        settings = product(enumerate(model.fit_risk), model.fit_alpha)
        for index, ((group, risk), alpha) in enumerate(settings, 1):
            eta = model.fit_prior_natural[2] if count == 2 else model.fit_eta[group]
            yield (
                f"gen{count}-{index:02}",
                count,
                {"alpha": float(alpha), "rs": float(risk), "eta": float(eta)},
            )


def _trial_data(result, alpha):
    trials = result["trials"]
    weights = np.asarray([trial["action_log_weights"] for trial in trials])
    probabilities = np.exp(log_softmax(alpha * weights, axis=-1))
    return {
        "states": [trial["states"] for trial in trials],
        "observations": [trial["observations"] for trial in trials],
        "actions": [trial["actions"] for trial in trials],
        "outcomes": [trial["outcomes"] for trial in trials],
        "action_probabilities": probabilities.tolist(),
        "selected_probability": [trial["probabilities"] for trial in trials],
        "log_likelihood": float(sum(sum(trial["log_probabilities"]) for trial in trials)),
        "random_draws_used": result["random_draws_used"],
    }


def _case(model, case_id, count, truth, rng, inputs):
    scenario = model.scenarios[4 if case_id == "demo" else 5]
    trial_count = scenario.trials
    common = {
        "seed": None,
        "n_trials": trial_count,
        "beta": model.beta,
        "omega": model.omega,
        "reversal_after": scenario.reversal_after or None,
        "record": False,
        "spm": True,
        "record_action_log_weights": True,
    }
    generation_draws = (
        rng.random(17 * trial_count) if inputs is None else inputs["generation_uniforms"]
    )
    generated = run_explore_mmp(model, **common, **truth, random_draws=generation_draws)
    generation = _trial_data(generated, truth["alpha"])
    if len(generation_draws) != generation["random_draws_used"]:
        raise ValueError(f"generation draw count does not match Figure 17 case {case_id}")
    fit = fit_behavior(
        generated["trials"],
        estimate_eta=count == 3,
        inference_mode="spm-publication",
        optimizer="spm-newton",
    )
    record = {
        "id": case_id,
        "parameter_count": count,
        "truth": truth,
        "generation": generation,
        "fit": {**asdict(fit), "estimate": fit.estimates, "interval": fit.interval},
    }
    if case_id != "demo":
        postfit_draws = (
            rng.random(6 * trial_count) if inputs is None else inputs["postfit_uniforms"]
        )
        # The original three-parameter postfit display restores the generating eta.
        replay_settings = {**fit.estimates, "eta": truth["eta"]}
        replay = run_explore_mmp(
            model,
            **common,
            **replay_settings,
            random_draws=postfit_draws,
            observed_trials=generation["observations"],
            observed_actions=generation["actions"],
        )
        replay_data = _trial_data(replay, replay_settings["alpha"])
        if len(postfit_draws) != replay_data["random_draws_used"]:
            raise ValueError(f"postfit draw count does not match Figure 17 case {case_id}")
        record["replay"] = {
            **replay_data,
            "parameters": replay_settings,
            "mean_log_score": replay_data["log_likelihood"] / (trial_count * 2),
            "mean_action_probability": float(np.mean(replay_data["selected_probability"])),
        }
    return record, fit


def _literal_averaging_models(search, archive):
    models = search["averaging_models"]
    candidate_indices = np.asarray(archive["candidate_indices"])
    native_indices = search["averaging_candidate_indices"]
    literal = np.asarray(archive["log_evidence"], dtype=float)
    stable = np.asarray(archive["stable_log_evidence"], dtype=float)
    conditions = np.asarray(archive["product_condition_numbers"], dtype=float)
    if (
        not np.array_equal(candidate_indices, native_indices)
        or any(
            values.shape != (len(models),) or not np.isfinite(values).all()
            for values in (literal, stable, conditions)
        )
        or np.any(conditions < 1)
    ):
        raise ValueError("Figure 17 literal BMA evidence does not match the native candidate order")
    native_stable = np.array([model["log_evidence"] for model in models])
    if not np.allclose(native_stable, stable, atol=_STABLE_EVIDENCE_ATOL, rtol=0):
        raise ValueError("Archived Figure 17 literal evidence has a different stable baseline")

    # The product determinant is ill-conditioned in the source runtime.
    # Its captured evidence sets only the categorical mixture weights.
    return [{**model, "log_evidence": value} for model, value in zip(models, literal, strict=True)]


def _source_average(search, inputs, samples, *, bma_mode="stable"):
    # The archive supplies the source orientation and which Gaussian slots the
    # source retained. The fitted native covariances supply every scale.
    models = search["averaging_models"]
    if "model_masks" in inputs or bma_mode == "literal":
        keep = np.stack([model["keep"] for model in models])
        if not np.array_equal(keep, inputs.get("model_masks")):
            raise ValueError("Figure 17 replay produced different ordered averaging models")
    if bma_mode == "literal":
        models = _literal_averaging_models(search, inputs["literal_bma"])
    spectra = []
    for model, source in zip(models, inputs["spectra"], strict=True):
        vectors = np.asarray(source["eigenvectors"])
        retained = np.asarray(source["retained"], dtype=bool)
        values = np.diag(vectors.T @ model["covariance"] @ vectors)
        signed = np.where(retained, np.maximum(0, values), np.minimum(-1e-300, values))
        spectra.append({"eigenvectors": vectors, "eigenvalues": signed})
    averaged = average_spm_models(
        models,
        samples=samples,
        uniform_draws=inputs["uniforms"],
        normal_draws=inputs["normals"],
        reference_spectra=spectra,
        align_reference_draws=True,
    )
    return {
        **averaged,
        "mode": bma_mode,
        "evidence_source": _BMA_EVIDENCE_SOURCES[bma_mode],
    }


def _group(fits, rng, inputs, *, bma_mode="stable"):
    prior, variance = inversion_prior()
    contrast, (age_mean, age_sd), samples = figure17_group_settings(len(fits))
    age = age_mean + age_sd * (
        rng.standard_normal(len(fits)) if inputs is None else np.asarray(inputs["age_normals"])
    )
    if age.shape != (len(fits),) or not np.isfinite(age).all():
        raise ValueError("Figure 17 group inputs need one finite age innovation per participant")
    design = np.column_stack((np.ones(len(fits)), contrast - contrast.mean(), age - age.mean()))
    full = fit_spm_peb(
        [fit.position for fit in fits],
        [fit.covariance for fit in fits],
        design,
        prior,
        np.eye(len(prior)) * variance,
        log_evidence=[fit.log_evidence for fit in fits],
    )
    search = search_spm_bmr(full)
    models = search["averaging_models"]
    if inputs is None:
        averaged = {
            **average_spm_models(models, samples=samples, seed=int(rng.integers(2**32))),
            "mode": bma_mode,
            "evidence_source": _BMA_EVIDENCE_SOURCES[bma_mode],
        }
    else:
        averaged = _source_average(search, inputs, samples, bma_mode=bma_mode)
    return {
        "effects": ["intercept", "group", "age"],
        "parameters": list(PARAMETERS),
        "design": design,
        "ages": age,
        "full": full,
        "search": search,
        "averaged": averaged,
        "inclusion_probability": search["inclusion_probability"],
    }


def _behavior_trace(case, key):
    history = case[key]
    for trial, actions in enumerate(history["actions"]):
        for decision, action in enumerate(actions):
            yield {
                "kind": key,
                "participant": case["id"],
                "model": case["parameter_count"],
                "trial": trial + 1,
                "decision": decision + 1,
                "action": action,
                "outcome": history["outcomes"][trial][decision],
                "state": history["states"][trial][decision + 1],
                "observations": history["observations"][trial][decision + 1],
                "action_probabilities": history["action_probabilities"][trial][decision],
                "observed_action_probability": history["selected_probability"][trial][decision],
            }


def run_figure17(seed: int, *, inputs: dict | None = None, bma_mode: str = "stable") -> dict:
    """Regenerate, invert, and aggregate all thirteen author scenarios.

    Witness inputs bind cross-runtime random choices and group innovations.
    Stable mode computes every group-average weight natively. Literal mode
    uses the archived SPM retained-model evidence for those weights. Both
    modes compute histories, fits, model search and reduced posteriors from GNN.
    """
    if bma_mode not in _BMA_EVIDENCE_SOURCES:
        raise ValueError(f"Unknown Figure 17 BMA mode {bma_mode!r}")
    if bma_mode == "literal" and (inputs is None or "literal_bma" not in inputs.get("group", {})):
        raise ValueError("Literal Figure 17 BMA requires an archived SPM evidence replay")
    model = load_explore_model()
    rng = np.random.default_rng(seed)
    specifications = list(figure17_cases(model))
    if inputs is not None and (
        inputs["seed"] != seed or set(inputs["cases"]) != {row[0] for row in specifications}
    ):
        raise ValueError("Figure 17 replay inputs do not match the requested seed and cases")
    records, fits = [], []
    for case_id, count, truth in specifications:
        record, fit = _case(
            model, case_id, count, truth, rng, None if inputs is None else inputs["cases"][case_id]
        )
        records.append(record)
        fits.append(fit)

    evidence = np.asarray([fit.log_evidence for fit in fits[1:]]).reshape(2, -1).T
    comparison = {
        **compare_models(evidence, spm=True),
        "log_evidence": evidence,
        "cohorts": "Separate source histories paired by grid position",
    }
    group = _group(
        fits[1 + evidence.shape[0] :],
        rng,
        None if inputs is None else inputs["group"],
        bma_mode=bma_mode,
    )
    recovery = [
        {
            "participant": case["id"],
            "model": case["parameter_count"],
            "parameter": name,
            "true": case["truth"][name],
            "estimate": case["fit"]["estimate"][name],
        }
        for case in records[1:]
        for name in PARAMETERS[: case["parameter_count"]]
    ]
    recovery_statistics = []
    for count in (2, 3):
        for parameter in PARAMETERS[:count]:
            pairs = [
                (row["true"], row["estimate"])
                for row in recovery
                if row["parameter"] == parameter and row["model"] == count
            ]
            true, estimate = np.asarray(pairs).T
            correlation = pearsonr(true, estimate) if np.ptp(estimate) else (np.nan, np.nan)
            recovery_statistics.append(
                {
                    "model": count,
                    "parameter": parameter,
                    "correlation": float(correlation[0]) if np.isfinite(correlation[0]) else None,
                    "p_value": float(correlation[1]) if np.isfinite(correlation[1]) else None,
                    "rmse": float(np.sqrt(np.mean((true - estimate) ** 2))),
                }
            )
    trace = [
        {"kind": "optimization", "participant": case["id"], "model": case["parameter_count"], **row}
        for case in records
        for row in case["fit"]["trajectory"]
    ]
    for case in records:
        for key in ("generation", "replay"):
            if key in case:
                trace.extend(_behavior_trace(case, key))
    summary = [
        {
            "kind": "participant_fit",
            "participant": case["id"],
            "model": case["parameter_count"],
            "truth": case["truth"],
            "estimate": case["fit"]["estimate"],
            "log_evidence": case["fit"]["log_evidence"],
            "log_likelihood": case["fit"]["log_likelihood"],
            "converged": case["fit"]["converged"],
            **(
                {
                    "postfit_mean_log_score": case["replay"]["mean_log_score"],
                    "postfit_mean_action_probability": case["replay"]["mean_action_probability"],
                }
                if "replay" in case
                else {}
            ),
        }
        for case in records
    ]
    summary.extend({"kind": "parameter_recovery", **row} for row in recovery_statistics)
    summary.append({"kind": "random_effects_model_comparison", **comparison})
    for effect_index, effect in enumerate(group["effects"]):
        for parameter_index, parameter in enumerate(PARAMETERS):
            group_index = effect_index * len(PARAMETERS) + parameter_index
            summary.append(
                {
                    "kind": "group_coefficient",
                    "effect": effect,
                    "parameter": parameter,
                    "bma_mode": bma_mode,
                    "full_mean": group["full"]["mean"][effect_index, parameter_index],
                    "full_variance": group["full"]["covariance"][group_index, group_index],
                    "averaged_mean": group["averaged"]["mean"][effect_index, parameter_index],
                    "averaged_variance": group["averaged"]["variance"][
                        effect_index, parameter_index
                    ],
                    "inclusion_probability": group["inclusion_probability"][
                        effect_index, parameter_index
                    ],
                }
            )
    return {
        "seed": seed,
        "profile": "spm-publication",
        "bma_mode": bma_mode,
        "rng": "archived-source-draws" if inputs is not None else "numpy",
        "cases": records,
        "demonstration": fits[0],
        "known": records[0]["truth"],
        "prior_parameters": dict(zip(PARAMETERS, map(float, model.fit_prior_natural), strict=True)),
        "recovery": recovery,
        "recovery_statistics": recovery_statistics,
        "comparison": comparison,
        "group": group,
        "trace": trace,
        "summary": summary,
        "gnn_source": ["models/explore_exploit.md", "models/figure17_group.md"],
    }
