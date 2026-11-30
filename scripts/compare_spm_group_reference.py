"""Check full PEB fitting, automatic reduction, and averaging against the Octave witness."""

import numpy as np
from spm_checks import Checks, dense, records

from step_by_step.fitting import inversion_prior
from step_by_step.spm_group_average import average_spm_models
from step_by_step.spm_group_search import search_spm_bmr
from step_by_step.spm_peb import fit_spm_peb

EVIDENCE_TOLERANCE = 1e-6
PROBABILITY_TOLERANCE = 1e-8
DRAW_TOLERANCE = 1e-7


def fit_group(case, proof):
    peb = case["PEB"]
    mean = dense(peb["Ep"]).T
    reference = {
        "mean": mean,
        "covariance": dense(peb["Cp"]),
        "prior_mean": dense(peb["M"]["pE"]).reshape(mean.shape),
        "prior_covariance": dense(peb["M"]["pC"]),
    }
    if "positions" not in case:
        return reference

    prior, variance = inversion_prior()
    prior = prior[: mean.shape[1]]
    prior_covariance = variance * np.eye(len(prior))
    proof.add("gnn_prior_mean", prior, case["prior"], atol=1e-14)
    proof.add("gnn_prior_covariance", prior_covariance, case["prior_covariance"], atol=0)
    fit = fit_spm_peb(
        case["positions"],
        np.moveaxis(case["covariances"], -1, 0),
        case["design"],
        prior,
        prior_covariance,
        log_evidence=case["log_evidence"],
    )
    for field, expected in reference.items():
        proof.add(f"full_peb_{field}", fit[field], expected)
    proof.add("full_peb_log_precision", fit["log_precision"], dense(peb["Eh"]).ravel())
    proof.add("full_peb_free_energy", fit["free_energy"], peb["F"], atol=EVIDENCE_TOLERANCE)
    return fit


def compare_search(search, run, proof):
    witness = run["witness"]
    rankings = iter(records(witness["rankings"]))
    rounds = records(witness["search"])
    winners = records(witness["winners"])
    proof.add("search_rounds", len(search["steps"]), len(winners), atol=0)
    if len(search["steps"]) != len(winners):
        raise ValueError("Native and stock SPM searches took different numbers of rounds")
    phase = 0
    for step, winner in zip(search["steps"], winners, strict=True):
        if step["screened_log_evidence"] is not None:
            ranking = next(rankings)
            proof.add(
                "screened_indices", step["free_indices"], dense(ranking["k"]).ravel() - 1, atol=0
            )
            proof.add(
                "single_removal_log_evidence",
                step["screened_log_evidence"],
                dense(ranking["F"]).ravel(),
                atol=EVIDENCE_TOLERANCE,
            )
        endpoint = rounds[phase]
        proof.add("endpoint_phase", endpoint["phase"], 1, atol=0)
        proof.add(
            "endpoint_log_evidence",
            step["endpoint_log_evidence"],
            dense(endpoint["F"]).ravel(),
            atol=EVIDENCE_TOLERANCE,
        )
        phase += 1
        if not step["skipped_subsets"]:
            joint = rounds[phase]
            proof.add("joint_phase", joint["phase"], 2, atol=0)
            phase += 1
        else:
            joint = endpoint
        proof.add(
            "candidate_indices", step["candidate_indices"], dense(joint["k"]).ravel() - 1, atol=0
        )
        proof.add(
            "candidate_drop_masks",
            step["drop_masks"],
            dense(joint["K"]).reshape(step["drop_masks"].shape),
            atol=0,
        )
        proof.add(
            "candidate_log_evidence",
            step["log_evidence"],
            dense(joint["F"]).ravel(),
            atol=EVIDENCE_TOLERANCE,
        )
        proof.add(
            "candidate_posteriors",
            step["posterior"],
            dense(winner["P"]).ravel(),
            atol=PROBABILITY_TOLERANCE,
        )
        proof.add("winning_candidate", step["selected_index"], winner["index"] - 1, atol=0)
        proof.add(
            "winning_keep_mask",
            step["keep_masks"][step["selected_index"]],
            dense(winner["after"]).ravel(),
            atol=0,
        )
    proof.add("search_phases", phase, len(rounds), atol=0)
    if next(rankings, None) is not None:
        raise ValueError("The stock search captured additional ranking rounds")

    bmr = run["BMR"]
    proof.add(
        "final_candidate_indices", search["candidate_indices"], dense(bmr["k"]).ravel() - 1, atol=0
    )
    proof.add(
        "final_candidate_drop_masks",
        search["drop_masks"],
        dense(bmr["K"]).reshape(search["drop_masks"].shape),
        atol=0,
    )
    proof.add(
        "final_candidate_log_evidence",
        search["log_evidence"],
        dense(bmr["F"]).ravel(),
        atol=EVIDENCE_TOLERANCE,
    )
    proof.add(
        "final_candidate_posteriors",
        search["posterior"],
        dense(bmr["P"]).ravel(),
        atol=PROBABILITY_TOLERANCE,
    )
    proof.add(
        "coefficient_inclusion",
        search["inclusion_probability"].ravel(),
        dense(run["BMA"]["Pp"]).ravel(),
        atol=PROBABILITY_TOLERANCE,
    )

    final_evidence = dense(bmr["F"]).ravel()
    expected = np.flatnonzero(final_evidence > final_evidence.max() - 8)
    proof.add("averaging_window_indices", search["averaging_candidate_indices"], expected, atol=0)
    models = search["averaging_models"]
    proof.add(
        "averaging_window_keep_masks",
        np.stack([model["keep"] for model in models]),
        ~dense(witness["model_masks"]).astype(bool).reshape(len(expected), -1),
        atol=0,
    )
    for model, reference in zip(models, records(witness["models"]), strict=True):
        proof.add("reduced_mean", model["mean"].ravel(), dense(reference["Ep"]).ravel(order="F"))
        proof.add("reduced_covariance", model["covariance"], dense(reference["Cp"]))
        proof.add(
            "reduced_log_evidence", model["log_evidence"], reference["F"], atol=EVIDENCE_TOLERANCE
        )


def compare_averaging(case, search, run):
    witness = run["witness"]
    models = search["averaging_models"]
    shape = models[0]["mean"].shape
    width, count = models[0]["mean"].size, len(models)
    uniforms = dense(witness["uniforms"]).ravel()
    normals = dense(witness["normal_tape"]).ravel()
    eigenvalues = dense(witness["eigenvalues"]).reshape(width, count)
    eigenvectors = dense(witness["eigenvectors"]).reshape(width, width, count)
    spectra = [
        {"eigenvalues": eigenvalues[:, i], "eigenvectors": eigenvectors[:, :, i]}
        for i in range(count)
    ]
    if len(uniforms) != 1000:
        raise ValueError("Expected 1,000 stochastic averages per stock SPM run")
    proof = Checks(f"{case}-average", len(uniforms), int(run["seed"]))
    replay = {
        "samples": len(uniforms),
        "uniform_draws": uniforms,
        "normal_draws": normals,
        "reference_spectra": spectra,
    }
    conditioned = average_spm_models(models, **replay)
    aligned = average_spm_models(models, align_reference_draws=True, **replay)
    expected_draws = dense(witness["samples"]).T.reshape((len(uniforms), *shape))
    proof.add("reference_basis_draws", conditioned["draws"], expected_draws, atol=DRAW_TOLERANCE)
    proof.add("aligned_draws", aligned["draws"], expected_draws, atol=DRAW_TOLERANCE)
    proof.add(
        "selected_models", aligned["model_indices"], dense(witness["selected"]).ravel() - 1, atol=0
    )
    proof.add("uniform_draws_consumed", aligned["uniform_draws_used"], len(uniforms), atol=0)
    proof.add("normal_draws_consumed", aligned["normal_draws_used"], len(normals), atol=0)
    proof.add(
        "normal_draws_per_sample",
        aligned["normal_draw_counts"],
        dense(witness["normal_lengths"]).ravel(),
        atol=0,
    )
    proof.add(
        "averaging_weights",
        aligned["model_probabilities"],
        dense(witness["weights"]).ravel(),
        atol=PROBABILITY_TOLERANCE,
    )
    mixture = witness["mixture"]
    proof.add("mixture_sample_count", aligned["uniform_draws_used"], mixture["nsamp"], atol=0)
    proof.add("mixture_eligible_count", len(aligned["eligible_models"]), mixture["Nocc"], atol=0)
    proof.add(
        "mixture_eligible_models", aligned["eligible_models"], dense(mixture["Mocc"]) - 1, atol=0
    )
    proof.add(
        "mixture_shifted_log_evidence",
        aligned["model_relative_log_evidence"],
        dense(mixture["F"]),
        atol=EVIDENCE_TOLERANCE,
    )
    proof.add(
        "mixture_relative_weights",
        aligned["model_unnormalized_weights"],
        dense(mixture["P"]),
        atol=EVIDENCE_TOLERANCE,
    )
    proof.add("mixture_mean", aligned["mean"], dense(mixture["Ep"]).T, atol=DRAW_TOLERANCE)
    proof.add(
        "mixture_sample_variance", aligned["variance"], dense(mixture["Cp"]).T, atol=DRAW_TOLERANCE
    )
    proof.add(
        "averaged_coefficients",
        aligned["mean"].ravel(),
        dense(run["BMA"]["Ep"]).ravel(),
        atol=DRAW_TOLERANCE,
    )
    proof.add(
        "averaged_covariance",
        np.diag(aligned["variance"].ravel()),
        dense(run["BMA"]["Cp"]),
        atol=DRAW_TOLERANCE,
    )
    return {
        **proof.result(),
        "coefficient_mean": aligned["mean"].tolist(),
        "coefficient_sample_variance": aligned["variance"].tolist(),
        "sampled_model_counts": np.bincount(aligned["model_indices"], minlength=count).tolist(),
    }


def compare_group(data, *, seeds):
    metadata = data["metadata"]
    cases = data["reference"]["cases"]
    if (
        metadata["entry_point"] != "spm_dcm_peb_bmc(PEB)"
        or metadata["spm_release"] != "7771"
        or metadata["rng"] != "twister"
        or tuple(metadata["seeds"]) != tuple(seeds)
        or set(cases) != {"exhaustive_peb", "greedy_twelve", "tutorial_nine"}
    ):
        raise ValueError("Unexpected source entry point, seeds, or automatic group cases")
    results = []
    for name, case in cases.items():
        subjects = len(case.get("positions", []))
        proof = Checks(name, subjects, None)
        search = search_spm_bmr(fit_group(case, proof), stable_averaging_evidence=False)
        search_steps = [
            {
                "free_coefficients": len(step["free_indices"]),
                "candidate_count": len(step["keep_masks"]),
                "single_removal_screen": step["screened_log_evidence"] is not None,
                "endpoint_shortcut": bool(step["skipped_subsets"]),
                "winning_keep": step["keep_masks"][step["selected_index"]].tolist(),
            }
            for step in search["steps"]
        ]
        if (
            name == "greedy_twelve"
            and sum(step["single_removal_screen"] for step in search_steps) < 2
        ):
            raise ValueError("The greedy witness must screen model candidates in multiple rounds")
        averages = []
        for seed in seeds:
            run = case["runs"][f"seed_{seed}"]
            if run["seed"] != seed:
                raise ValueError(f"{name} contains a mislabeled group witness seed")
            compare_search(search, run, proof)
            averages.append(compare_averaging(name, search, run))
        results.append(
            {
                "id": name,
                "subjects": subjects,
                "parameters": dense(case["PEB"]["Ep"]).shape[0],
                "effects": dense(case["PEB"]["Ep"]).shape[1],
                "search": proof.result(),
                "search_steps": search_steps,
                "coefficient_inclusion_probability": search["inclusion_probability"].tolist(),
                "averaging_window_size": len(search["averaging_models"]),
                "averages": averages,
            }
        )
    return {
        "passed": all(
            case["search"]["passed"] and all(run["passed"] for run in case["averages"])
            for case in results
        ),
        "entry_point": metadata["entry_point"],
        "random_generator": metadata["rng"],
        "seeds": [int(seed) for seed in seeds],
        "reference_adapters": {
            key: metadata[key]
            for key in ("graphics_adapter", "rng_adapter", "scratch_adapter")
            if key in metadata
        },
        "cases": results,
    }
