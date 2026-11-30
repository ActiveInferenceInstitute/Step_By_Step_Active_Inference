"""Verify the entire native GNN Figure 17 workflow against a pinned SPM run."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.special import softmax
from spm_checks import Checks, dense, records

from step_by_step.figure17 import _source_average, run_figure17
from step_by_step.fitting import PARAMETERS, inversion_prior
from step_by_step.reference import COMPANION_REVISION, SPM_REVISION
from step_by_step.spm_group_search import search_spm_bmr

PROBABILITY_ATOL = 1e-10
FIT_ATOL = 2e-6
GROUP_ATOL = 3e-6


def _source(mat):
    source = loadmat(mat, simplify_cells=True)
    metadata = source["metadata"]
    if (
        metadata["author_revision"] != COMPANION_REVISION
        or metadata["spm_revision"] != SPM_REVISION
        or str(metadata["spm_release"]) != "7771"
    ):
        raise ValueError(f"Unexpected author or SPM revision in {mat.name}")
    return source


def _provenance(demo, cohorts, group, seed, participant_metadata=None):
    keys = (
        "engine",
        "runtime",
        "architecture",
        "spm_release",
        "spm_revision",
        "author_revision",
        "rng",
    )
    stamp = {key: demo[key] for key in keys}
    if any(record[key] != stamp[key] for record in (cohorts, group) for key in keys):
        raise ValueError("Figure 17 MAT files came from different reference runtimes")
    if demo["index_base"] != 1 or cohorts["index_base"] != 1:
        raise ValueError("Figure 17 history indices must be one based")
    stream_layout = cohorts.get("stream_layout", "source_continuous")
    if stream_layout == "independent_participant_streams":
        if cohorts["group_seed"] != seed + 4000:
            raise ValueError("The source group stream seed does not match the control schedule")
        stamp["participant_seeds"] = {
            f"gen{count}-{index:02}": seed + count * 1000 + index
            for count in (2, 3)
            for index in range(1, 7)
        }
        participant_metadata = np.asarray(participant_metadata, dtype=object)
        if participant_metadata.shape != (2, 6):
            raise ValueError("Controlled cohorts require a source stamp for each participant")
        adapters = {}
        for (row, index), participant in np.ndenumerate(participant_metadata):
            if not isinstance(participant, dict):
                participant = vars(participant)
            count = row + 2
            key = f"gen{count}-{index + 1:02}"
            if (
                any(participant[field] != stamp[field] for field in keys)
                or participant["stream_layout"] != stream_layout
                or participant["seed"] != seed
                or participant["parameters"] != count
                or participant["participant_index"] != index + 1
                or participant["participant_seed"] != stamp["participant_seeds"][key]
            ):
                raise ValueError(f"The source stamp for {key} does not match its witness")
            adapters[key] = participant.get("likelihood_adapter", "literal")
        stamp["likelihood_adapters"] = adapters
        stamp["group_seed"] = int(cohorts["group_seed"])
    elif stream_layout != "source_continuous":
        raise ValueError(f"Unexpected seed layout {stream_layout}")
    return {**stamp, "stream_layout": stream_layout, "demonstration_seed": seed}


def _source_bma_evidence(reduction):
    factors = [dense(reduction[key]) for key in ("rP", "qP", "sC", "precision_prior_inverse")]
    log_determinants = np.array([np.linalg.slogdet(factor)[1] for factor in factors])
    energy_terms = reduction["energy_terms"] @ [1, 1, -1, -1]
    return (
        (reduction["log_determinant"] - energy_terms) / 2,
        (log_determinants.sum() - energy_terms) / 2,
    )


def _literal_bma_archive(run):
    witness = run["witness"]
    search_scores = dense(run["BMR"]["F"]).ravel()
    candidates = np.flatnonzero(search_scores > search_scores.max() - 8)
    reductions = records(witness["reductions"])
    return {
        "candidate_indices": candidates.tolist(),
        "log_evidence": [float(model["F"]) for model in records(witness["models"])],
        "stable_log_evidence": [
            float(_source_bma_evidence(reduction)[1]) for reduction in reductions
        ],
        "product_condition_numbers": [
            float(reduction["singular_values"][0] / reduction["singular_values"][-1])
            for reduction in reductions
        ],
    }


def _inputs(seed, cases, group):
    witness = group["run"]["witness"]
    model_masks = np.atleast_2d(dense(witness["model_masks"])).astype(bool)
    count, width = model_masks.shape
    eigenvectors = dense(witness["eigenvectors"]).reshape(width, width, count)
    retained = dense(witness["eigenvalues"]).reshape(width, count) >= 0
    return {
        "seed": seed,
        "cases": {
            key: {
                "generation_uniforms": dense(case["generated"]["draws"]).ravel().tolist(),
                **(
                    {"postfit_uniforms": dense(case["postfit"]["draws"]).ravel().tolist()}
                    if "postfit" in case
                    else {}
                ),
            }
            for key, case in cases.items()
        },
        "group": {
            "age_normals": dense(group["age_normals"]).ravel().tolist(),
            "model_masks": (~model_masks).tolist(),
            "uniforms": dense(witness["uniforms"]).ravel().tolist(),
            "normals": dense(witness["normal_tape"]).ravel().tolist(),
            "literal_bma": _literal_bma_archive(group["run"]),
            "spectra": [
                {
                    "eigenvectors": eigenvectors[:, :, index].tolist(),
                    "retained": retained[:, index].tolist(),
                }
                for index in range(count)
            ],
        },
    }


def _history(proof, name, native, source, *, atol):
    expected = {
        "observations": source["observations"].transpose(2, 1, 0) - 1,
        "actions": source["actions"][1].T - 1,
        "states": source["states"].transpose(2, 1, 0) - 1,
    }
    for field, stock in expected.items():
        proof.add(f"{name}_{field}", native[field], stock, atol=0)
    proof.add(
        f"{name}_action_probabilities",
        native["action_probabilities"],
        source["probabilities"].transpose(2, 1, 0),
        atol=atol,
    )
    proof.add(
        f"{name}_observed_choice_probability",
        native["selected_probability"],
        source["scored_probabilities"].T,
        atol=atol,
    )
    proof.add(
        f"{name}_action_log_likelihood",
        native["log_likelihood"],
        source["action_log_likelihood"],
        atol=atol * 64,
    )
    proof.add(f"{name}_draws_consumed", native["random_draws_used"], len(source["draws"]), atol=0)


def _individual(seed, native, source):
    proof = Checks(native["id"], len(native["generation"]["actions"]), seed)
    _history(proof, "generation", native["generation"], source["generated"], atol=PROBABILITY_ATOL)
    ref = source.get("fit", source)
    fit = native["fit"]
    names = list(ref["parameter_names"])
    prior, prior_variance = inversion_prior()
    width = len(names)
    proof.add("inversion_prior", prior[:width], [ref["prior"][key] for key in names], atol=1e-14)
    proof.add(
        "inversion_prior_covariance",
        np.eye(width) * prior_variance,
        ref["prior_covariance"],
        atol=1e-14,
    )
    proof.add(
        "true_parameters", [native["truth"][key] for key in PARAMETERS], source["truth"], atol=0
    )
    proof.add(
        "posterior_center", fit["position"], [ref["posterior"][key] for key in names], atol=FIT_ATOL
    )
    proof.add(
        "natural_posterior",
        [fit["estimate"][key] for key in names],
        ref["posterior_natural"],
        atol=FIT_ATOL * 24,
    )
    proof.add("posterior_covariance", fit["covariance"], ref["covariance"], atol=FIT_ATOL)
    proof.add("variational_free_energy", fit["log_evidence"], ref["evidence"], atol=FIT_ATOL)
    native_steps, stock_steps = fit["trajectory"], records(ref["trajectory"])
    proof.add("newton_iterations", len(native_steps), len(stock_steps), atol=0)
    for native_step, source_step in zip(native_steps, stock_steps):
        for native_field, source_field, tolerance in (
            ("transformed_position", "position", FIT_ATOL),
            ("log_evidence", "evidence", FIT_ATOL),
            ("log_likelihood", "log_likelihood", FIT_ATOL),
            ("covariance", "covariance", FIT_ATOL),
            ("accepted", "accepted", 0),
        ):
            proof.add(
                f"newton_{source_field}",
                native_step[native_field],
                source_step[source_field],
                atol=tolerance,
            )
    if "postfit" in source:
        replay = native["replay"]
        _history(proof, "postfit", replay, source["postfit"], atol=FIT_ATOL)
        proof.add(
            "postfit_parameters",
            [replay["parameters"][key] for key in PARAMETERS],
            source["replay_parameters"],
            atol=FIT_ATOL * 24,
        )
        proof.add(
            "postfit_mean_log_score",
            replay["mean_log_score"],
            source["mean_log_likelihood"],
            atol=FIT_ATOL,
        )
        proof.add(
            "postfit_mean_action_probability",
            replay["mean_action_probability"],
            source["mean_action_probability"],
            atol=FIT_ATOL,
        )
    return proof.result()


def _cohort(seed, native, source):
    proof = Checks("recovery-and-bms", 6, seed)
    for count, stock in zip((2, 3), source["recovery"], strict=True):
        cases = [case for case in native["cases"][1:] if case["parameter_count"] == count]
        true = [[case["truth"][key] for key in PARAMETERS[:count]] for case in cases]
        estimate = [[case["fit"]["estimate"][key] for key in PARAMETERS[:count]] for case in cases]
        proof.add(f"cohort_{count}_truth_grid", true, stock["truth"], atol=0)
        proof.add(f"cohort_{count}_estimate_grid", estimate, stock["estimates"], atol=FIT_ATOL * 24)
        proof.add(
            f"cohort_{count}_mean_log_likelihood",
            [case["replay"]["mean_log_score"] for case in cases],
            stock["mean_log_likelihood"],
            atol=FIT_ATOL,
        )
        proof.add(
            f"cohort_{count}_mean_action_probability",
            [case["replay"]["mean_action_probability"] for case in cases],
            stock["mean_action_probability"],
            atol=FIT_ATOL,
        )
        for field, source_field, tolerance in (
            ("correlation", "correlation", FIT_ATOL),
            ("p_value", "significance", FIT_ATOL),
        ):
            calculated = [
                row[field] for row in native["recovery_statistics"] if row["model"] == count
            ]
            proof.add(f"cohort_{count}_{field}", calculated, stock[source_field], atol=tolerance)
    bms = native["comparison"]
    for native_field, source_field in (
        ("log_evidence", "log_evidence"),
        ("expected_frequencies", "expected_frequency"),
        ("exceedance", "exceedance"),
        ("protected_exceedance", "protected_exceedance"),
        ("omnibus_risk", "omnibus_risk"),
    ):
        proof.add(
            f"bms_{native_field}", bms[native_field], source["bms"][source_field], atol=FIT_ATOL
        )
    return proof.result()


def _reduced_evidence(proof, witness, native, conditioned):
    raw = np.array([entry["F"] for entry in records(witness["models"])])
    stable = []
    conditions = []
    for reduction, stock_evidence in zip(records(witness["reductions"]), raw, strict=True):
        source_literal, source_stable = _source_bma_evidence(reduction)
        proof.add("stock_literal_retained_evidence", stock_evidence, source_literal, atol=1e-10)
        if "stable_F" in reduction:
            proof.add(
                "stock_stable_retained_evidence", source_stable, reduction["stable_F"], atol=1e-10
            )
        stable.append(source_stable)
        singular = reduction["singular_values"]
        conditions.append(float(singular[0] / singular[-1]))
    stable = np.asarray(stable)
    native_evidence = [model["log_evidence"] for model in native]
    conditioned_evidence = [model["log_evidence"] for model in conditioned]
    proof.add("bmr_retained_model_stable_evidence", native_evidence, stable, atol=GROUP_ATOL)
    proof.add("bmr_conditioned_stable_evidence", conditioned_evidence, stable, atol=1e-8)
    stable_weights = softmax(stable)
    stock_weights = dense(witness["weights"]).ravel()
    proof.add("stock_literal_bma_model_probabilities", softmax(raw), stock_weights, atol=1e-10)
    roundoff = {
        "product_condition_numbers": conditions,
        "stock_log_evidence": raw.tolist(),
        "stable_log_evidence": stable.tolist(),
        "stock_model_probabilities": stock_weights.tolist(),
        "stable_model_probabilities": stable_weights.tolist(),
        "log_evidence_max_abs": float(np.max(np.abs(stable - raw))),
        "model_probability_max_abs": float(np.max(np.abs(stable_weights - stock_weights))),
    }
    return stable_weights, roundoff


def _reference_samples(witness, probabilities, shape):
    """Reconstruct SPM samples from its means, spectral basis, and raw draws."""
    models = records(witness["models"])
    width = int(np.prod(shape))
    values = dense(witness["eigenvalues"]).reshape(width, len(models))
    vectors = dense(witness["eigenvectors"]).reshape(width, width, len(models))
    means = [dense(model["Ep"]).ravel(order="F") for model in models]
    factors = []
    for index in range(len(models)):
        retained = values[:, index] >= 0
        factors.append(vectors[:, :, index][:, retained] * np.sqrt(values[retained, index]))
    uniforms = dense(witness["uniforms"]).ravel()
    normals = dense(witness["normal_tape"]).ravel()
    cumulative = np.cumsum(probabilities)
    selected = np.searchsorted(cumulative, uniforms, side="left")
    offset = 0
    counts = []
    draws = []
    for index in selected:
        factor = factors[index]
        count = factor.shape[1]
        draws.append(means[index] + factor @ normals[offset : offset + count])
        counts.append(count)
        offset += count
    if offset != len(normals):
        raise ValueError("The comparison's model selections consumed a different Gaussian tape")
    return selected, counts, np.asarray(draws), cumulative


def _compare_samples(proof, average, literal_average, run, stable_weights, shape):
    witness = run["witness"]
    stock = dense(witness["samples"]).T
    raw_selected, raw_counts, raw_replay, raw_cutoffs = _reference_samples(
        witness, dense(witness["weights"]).ravel(), shape
    )
    stable_selected, stable_counts, stable_replay, stable_cutoffs = _reference_samples(
        witness, stable_weights, shape
    )
    proof.add(
        "stock_literal_bma_sample_models",
        raw_selected,
        dense(witness["selected"]).ravel() - 1,
        atol=0,
    )
    proof.add(
        "stock_literal_bma_sample_normal_counts",
        raw_counts,
        dense(witness["normal_lengths"]).ravel(),
        atol=0,
    )
    proof.add("stock_literal_bma_sample_values", raw_replay, stock, atol=1e-12)
    proof.add(
        "stock_literal_bma_mean",
        raw_replay.mean(axis=0),
        dense(run["BMA"]["Ep"]).ravel(),
        atol=1e-12,
    )
    proof.add(
        "stock_literal_bma_covariance",
        np.diag(raw_replay.var(axis=0, ddof=1)),
        dense(run["BMA"]["Cp"]),
        atol=1e-12,
    )
    literal_draws = literal_average["draws"].reshape(len(stock), -1)
    proof.add("bma_literal_sample_models", literal_average["model_indices"], raw_selected, atol=0)
    proof.add(
        "bma_literal_sample_normal_counts",
        literal_average["normal_draw_counts"],
        raw_counts,
        atol=0,
    )
    proof.add("bma_literal_sample_draws", literal_draws, stock, atol=GROUP_ATOL)
    proof.add(
        "bma_literal_mean",
        literal_average["mean"].ravel(),
        dense(run["BMA"]["Ep"]).ravel(),
        atol=GROUP_ATOL,
    )
    proof.add(
        "bma_literal_sample_covariance",
        literal_average["variance"].ravel(),
        np.diag(dense(run["BMA"]["Cp"])),
        atol=GROUP_ATOL,
    )

    native_draws = average["draws"].reshape(len(stock), -1)
    proof.add("bma_sample_models", average["model_indices"], stable_selected, atol=0)
    proof.add("bma_sample_normal_counts", average["normal_draw_counts"], stable_counts, atol=0)
    proof.add("bma_sample_draws", native_draws, stable_replay, atol=GROUP_ATOL)
    proof.add("bma_mean", average["mean"].ravel(), stable_replay.mean(axis=0), atol=GROUP_ATOL)
    proof.add(
        "bma_sample_covariance",
        average["variance"].ravel(),
        stable_replay.var(axis=0, ddof=1),
        atol=GROUP_ATOL,
    )

    selection_changes = []
    for sample in np.flatnonzero(raw_selected != stable_selected):
        literal, stable = int(raw_selected[sample]), int(stable_selected[sample])
        uniform = float(witness["uniforms"][sample])
        cutoffs = []
        for boundary in range(min(literal, stable), max(literal, stable)):
            raw_cutoff, stable_cutoff = (
                float(raw_cutoffs[boundary]),
                float(stable_cutoffs[boundary]),
            )
            if not min(raw_cutoff, stable_cutoff) < uniform <= max(raw_cutoff, stable_cutoff):
                raise ValueError("Retained-model selection changed outside the cutoff interval")
            cutoffs.append({"literal": raw_cutoff, "stable": stable_cutoff})
        selection_changes.append(
            {
                "sample": int(sample + 1),
                "uniform": uniform,
                "literal_model": literal + 1,
                "stable_model": stable + 1,
                "native_literal_model": int(literal_average["model_indices"][sample] + 1),
                "native_stable_model": int(average["model_indices"][sample] + 1),
                "cutoffs": cutoffs,
            }
        )
    return {
        "selection_changes": selection_changes,
        "native_to_literal_sample_max_abs": float(np.max(np.abs(native_draws - stock))),
        "native_to_literal_mean_max_abs": float(
            np.max(np.abs(average["mean"].ravel() - dense(run["BMA"]["Ep"]).ravel()))
        ),
        "native_to_literal_variance_max_abs": float(
            np.max(np.abs(average["variance"].ravel() - np.diag(dense(run["BMA"]["Cp"]))))
        ),
    }


def _group(seed, native, source, inputs):
    proof = Checks("peb-bmr-bma", 6, seed)
    peb, run = source["PEB"], source["run"]
    proof.add("simulated_ages", native["ages"], source["ages"], atol=PROBABILITY_ATOL)
    proof.add("centered_group_design", native["design"], source["design"], atol=PROBABILITY_ATOL)
    full = native["full"]
    shape = full["mean"].shape
    source_posterior = {
        "mean": dense(peb["Ep"]).T,
        "covariance": dense(peb["Cp"]),
        "prior_mean": dense(peb["M"]["pE"]).reshape(shape),
        "prior_covariance": dense(peb["M"]["pC"]),
    }
    for field, stock in (
        *source_posterior.items(),
        ("log_precision", dense(peb["Eh"]).ravel()),
        ("free_energy", peb["F"]),
    ):
        proof.add(f"full_peb_{field}", full[field], stock, atol=GROUP_ATOL)
    search, bmr, witness = native["search"], run["BMR"], run["witness"]
    proof.add(
        "bmr_candidate_indices", search["candidate_indices"], dense(bmr["k"]).ravel() - 1, atol=0
    )
    proof.add(
        "bmr_candidate_drop_masks",
        search["drop_masks"],
        dense(bmr["K"]).reshape(search["drop_masks"].shape),
        atol=0,
    )
    proof.add("bmr_posteriors", search["posterior"], dense(bmr["P"]).ravel(), atol=GROUP_ATOL)
    proof.add(
        "bmr_selected_keep",
        search["selected_keep"],
        dense(records(witness["winners"])[-1]["after"]).ravel(),
        atol=0,
    )
    proof.add(
        "bmr_inclusion",
        native["inclusion_probability"].ravel(),
        dense(run["BMA"]["Pp"]).ravel(),
        atol=GROUP_ATOL,
    )
    models = search["averaging_models"]
    reference_masks = ~np.atleast_2d(dense(witness["model_masks"])).astype(bool)
    proof.add(
        "bmr_retained_model_keep",
        np.stack([model["keep"] for model in models]),
        reference_masks,
        atol=0,
    )
    for model, stock in zip(search["averaging_models"], records(witness["models"]), strict=True):
        proof.add(
            "bmr_retained_model_mean",
            model["mean"].ravel(),
            dense(stock["Ep"]).ravel(order="F"),
            atol=GROUP_ATOL,
        )
        proof.add(
            "bmr_retained_model_covariance",
            model["covariance"],
            dense(stock["Cp"]),
            atol=GROUP_ATOL,
        )
    conditioned = search_spm_bmr(source_posterior)
    stock_scores = dense(bmr["F"]).ravel()
    proof.add("bmr_conditioned_log_evidence", conditioned["log_evidence"], stock_scores, atol=1e-8)
    proof.add(
        "bmr_conditioned_candidate_posteriors",
        conditioned["posterior"],
        dense(bmr["P"]).ravel(),
        atol=1e-8,
    )
    proof.add(
        "bmr_conditioned_candidate_masks", conditioned["drop_masks"], search["drop_masks"], atol=0
    )
    raw_residual = np.abs(search["log_evidence"] - stock_scores)
    propagated = np.abs(search["log_evidence"] - conditioned["log_evidence"])
    grid_diagnostic = {
        "candidates": len(raw_residual),
        "native_to_stock_log_evidence_max_abs": float(raw_residual.max()),
        "original_absolute_benchmark": GROUP_ATOL,
        "original_absolute_benchmark_exceedances": int(np.count_nonzero(raw_residual > GROUP_ATOL)),
        "same_algorithm_input_propagation_max_abs": float(propagated.max()),
    }
    probabilities, stock_roundoff = _reduced_evidence(
        proof, witness, search["averaging_models"], conditioned["averaging_models"]
    )
    sample_count = len(witness["uniforms"])
    literal_average = native["averaged"]
    average = _source_average(search, inputs, sample_count, bma_mode="stable")
    proof.add("bma_uniform_draws_consumed", average["uniform_draws_used"], sample_count, atol=0)
    proof.add(
        "bma_normal_draws_consumed",
        average["normal_draws_used"],
        len(witness["normal_tape"]),
        atol=0,
    )
    proof.add(
        "bma_stable_model_probabilities",
        average["model_probabilities"],
        probabilities,
        atol=GROUP_ATOL,
    )
    proof.add(
        "bma_literal_model_probabilities",
        literal_average["model_probabilities"],
        dense(witness["weights"]).ravel(),
        atol=1e-10,
    )
    proof.add(
        "bma_literal_uniform_draws_consumed",
        literal_average["uniform_draws_used"],
        sample_count,
        atol=0,
    )
    proof.add(
        "bma_literal_normal_draws_consumed",
        literal_average["normal_draws_used"],
        len(witness["normal_tape"]),
        atol=0,
    )
    sampling = _compare_samples(proof, average, literal_average, run, probabilities, shape)
    return {
        **proof.result(),
        "bmr_literal_grid_diagnostic": grid_diagnostic,
        "stock_volume_roundoff": stock_roundoff,
        "stock_sampling_comparison": sampling,
    }


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed-files",
        nargs=3,
        action="append",
        type=Path,
        metavar=("DEMO", "COHORTS", "GROUP"),
        required=True,
    )
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    options = parser.parse_args()
    inputs_archive = {"seeds": {}}
    by_seed = {}
    hashes = {}
    sources = []
    for files in options.seed_files:
        demo, cohorts, group = map(_source, files)
        seed = int(demo["metadata"]["seed"])
        if seed in by_seed or any(
            source["metadata"]["seed"] != seed for source in (cohorts, group)
        ):
            raise ValueError("Reference inputs must agree on one distinct seed per triplet")
        cases = {"demo": demo["demo"]}
        for count, key in ((2, "two"), (3, "three")):
            cases.update(
                {f"gen{count}-{i:02}": case for i, case in enumerate(cohorts["cohorts"][key], 1)}
            )
        inputs = _inputs(seed, cases, group["reference"])
        source_stamp = _provenance(
            demo["metadata"],
            cohorts["metadata"],
            group["metadata"],
            seed,
            cohorts["cohorts"].get("participant_metadata"),
        )
        inputs["source"] = source_stamp
        inputs_archive["seeds"][str(seed)] = inputs
        native = run_figure17(seed, inputs=inputs, bma_mode="literal")
        rows = [_individual(seed, case, cases[case["id"]]) for case in native["cases"]]
        rows += [
            _cohort(seed, native, cohorts["cohorts"]),
            _group(seed, native["group"], group["reference"], inputs["group"]),
        ]
        by_seed[str(seed)] = {
            "passed": all(row["passed"] for row in rows),
            "source": source_stamp,
            "checks": rows,
        }
        for suffix, path in zip(("demo", "cohorts", "group"), files, strict=True):
            key = path.name
            if key in hashes:
                raise ValueError(f"Duplicate witness filename {key}")
            hashes[key] = _sha(path)
            sources.append({"seed": seed, "role": suffix, "name": key})
        print(
            f"Figure 17 seed {seed} {'passed' if by_seed[str(seed)]['passed'] else 'failed'}",
            flush=True,
        )
    _write(options.inputs, inputs_archive)
    if not by_seed:
        raise ValueError("No Figure 17 seed was compared")
    passed = all(entry["passed"] for entry in by_seed.values())
    _write(
        options.report,
        {
            "passed": passed,
            "witness_sha256": hashes,
            "sources": sources,
            "inputs_sha256": _sha(options.inputs),
            "results_by_seed": by_seed,
        },
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
