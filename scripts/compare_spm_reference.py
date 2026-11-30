"""Compare native GNN runs with witnesses from the frozen SPM source runner."""

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from compare_spm_group_reference import compare_group
from compare_supplement_reference import compare as compare_supplement
from scipy.io import loadmat
from scipy.sparse import issparse
from spm_checks import Checks

from step_by_step.fitting import compare_models, fit_behavior
from step_by_step.gnn_models import load_auditory_models, load_explore_model
from step_by_step.hierarchy import run_auditory_mmp
from step_by_step.inference import normalize
from step_by_step.neural import flat_neural_readouts
from step_by_step.reference import COMPANION_REVISION, SPM_REVISION
from step_by_step.simulations import simulate_explore
from step_by_step.spm_peb import fit_spm_peb, reduce_spm_peb

SEED = 20220204
FLAT = {
    "explore-averse": (4, 1, None),
    "explore-seeking": (8, 1, None),
    "learning-rs3": (3, 30, None),
    "learning": (4, 30, None),
    "reversal-rs3": (3, 32, 4),
    "reversal": (4, 32, 4),
}
AUDITORY = ("auditory-standard", "auditory-deviant", "auditory-control")
FACTORS = ("context", "behavior")
AUDITORY_FACTORS = ("sequence", "phase", "report")


def trials_in(record):
    return [record["trials"]] if isinstance(record["trials"], dict) else record["trials"]


def flat_history(trial):
    actions = np.asarray(trial["u"][1], dtype=int) - 1
    observations = np.asarray(trial["o"].T, dtype=int) - 1
    return {
        "context": int(trial["s"][0, 0]) - 1,
        "actions": actions.tolist(),
        "observations": observations.tolist(),
        "outcomes": [
            int(observations[index + 1, 0 if action == 1 else 1]) - 1 if action else 0
            for index, action in enumerate(actions)
        ],
    }


def _check_flat_trial(proof, model, run, record, i, ref, *, replayed_states):
    """Compare one trial of a flat run with its SPM record; return the action probabilities."""
    modeled = run["trials"][i]
    proof.add("actions", modeled["actions"], ref["u"][1] - 1, atol=0)
    proof.add("observations", np.array(modeled["observations"]).T, ref["o"] - 1, atol=0)
    if replayed_states:
        proof.add("hidden_states", np.array(modeled["states"]).T, ref["s"] - 1, atol=0)
    frames = [run["initial_inference"][i], *run["trace"][2 * i : 2 * i + 2]]
    probabilities = np.array([frm["action_probabilities"] for frm in frames[1:]]).T
    proof.add("action_P", probabilities, ref["P"])
    proof.add("policy_R", np.array([frm["policy_posterior"] for frm in frames]).T, ref["R"])
    proof.add("state_F", -np.array([frm["variational_free_energy"] for frm in frames]).T, ref["F"])
    prospective = [
        frames[0]["expected_free_energy"],
        *(frm["post_observation_efe"] for frm in frames[1:]),
    ]
    proof.add("expected_G", -np.array(prospective).T, ref["G"])
    proof.add("aggregate_H", -np.array([frm["aggregate_free_energy"] for frm in frames]), ref["H"])
    proof.add(
        "policy_iterations_un",
        np.concatenate([frm["policy_iterations"] for frm in frames]).T,
        ref["un"],
    )
    precision = np.concatenate([frm["precision"][1:] for frm in frames])
    proof.add("precision_w", [frm["precision"][-1] for frm in frames], ref["w"])
    proof.add("precision_wn", precision, ref["wn"])
    proof.add("dopamine_dn", 8 * np.gradient(precision) + precision / 8, ref["dn"])
    for j, name in enumerate(FACTORS):
        proof.add(
            f"final_Q_{name}",
            np.asarray(frames[-1]["state_policy_beliefs"][name]).transpose(2, 1, 0),
            ref["Q"][j],
        )
        proof.add(f"final_X_{name}", np.asarray(frames[-1]["state_beliefs"][name]).T, ref["X"][j])
        for key, field, trim in (
            ("xn", "state_iterations", 1),
            ("vn", "state_prediction_errors", 0),
        ):
            iterations = [
                np.einsum(
                    "p,ipjs->isj", frm["policy_posterior"], np.asarray(frm[field][name])[trim:]
                )
                for frm in frames
            ]
            proof.add(f"{key}_{name}", np.stack(iterations, axis=-1), ref[key][j])
    summary = run["summary"][i]
    proof.add(
        "learning_d_context",
        [summary["concentration_left"], summary["concentration_right"]],
        ref["d"][0],
    )
    proof.add("learning_d_behavior", summary["concentration_behavior"], ref["d"][1])
    for j, likelihood_table in enumerate(model.process_likelihoods):
        proof.add(f"likelihood_A_{j}", likelihood_table, ref["A"][j])
    for j, transition in enumerate(
        (model.process_context_transition, model.process_behavior_transition)
    ):
        proof.add(f"transition_B_{j}", transition, ref["B"][j])
    for j, pref in enumerate(run["outcome_preferences"]):
        proof.add(f"preference_C_{j}", np.log(pref + model.log_epsilon), ref["C"][j])
    proof.add("policy_controls_V", model.policy_controls, ref["V"] - 1, atol=0)
    if "firing" in record:
        firing, lfp, spectrum = flat_neural_readouts(frames)
        proof.add("selected_spm_firing", firing, _dense(record["firing"]))
        proof.add("selected_spm_lfp", lfp, _dense(record["lfp"]))
        proof.add("selected_spm_spectrum", spectrum, record["spectral"])
    return probabilities


def compare_flat(record, *, parameters=None, scorer=None):
    """Replay one flat SPM record natively and compare every stored quantity.

    Without `parameters` the scenario's cataloged settings apply and the run consumes the
    archived uniforms. With them, the run is forced through the recorded history. `scorer`
    holds the MATLAB action array of a fitting case; when given, the second return value is
    the log likelihood of those actions under the native action probabilities.
    """
    identifier, seed = record["id"], int(record["seed"])
    spm_trials = trials_in(record)
    model = load_explore_model()
    tape = np.asarray(record["uniforms"]).reshape(-1)
    fixed_observations = None
    if parameters is None:
        risk, count, reversal = FLAT[identifier]
        alpha, eta = model.alpha, model.eta
        if len(spm_trials) != count:
            raise ValueError(f"Wrong trial count for {identifier}")
        examples = [flat_history(trial) for trial in spm_trials] if not len(tape) else None
    else:
        alpha, risk, eta = parameters
        count, reversal = len(spm_trials), None
        examples = [flat_history(trial) for trial in spm_trials]
        if identifier == "outcome-only":
            fixed_observations = [trial["observations"] for trial in examples]
            examples = None
    run = simulate_explore(
        seed,
        rs=risk,
        n_trials=count,
        reversal_after=reversal,
        alpha=alpha,
        eta=eta,
        forced_trials=examples,
        inference_mode="spm-publication",
        random_draws=tape if examples is None else None,
        observed_trials=fixed_observations,
    )
    proof = Checks(identifier, count, seed)
    if examples is None or parameters is None:
        proof.add("uniforms_consumed", run["random_draws_used"], len(tape), atol=0)
    likelihood = 0.0
    for i, ref in enumerate(spm_trials):
        probabilities = _check_flat_trial(
            proof,
            model,
            run,
            record,
            i,
            ref,
            replayed_states=examples is None or parameters is None,
        )
        if scorer is not None:
            likelihood += sum(
                np.log(
                    probabilities[np.asarray(scorer[i][1], dtype=int) - 1, [0, 1]]
                    + np.finfo(float).eps
                )
            )
    return proof, float(likelihood)


def auditory_inputs(model, reference):
    """Align declared conditional tensors and indices before comparing a run."""
    upper_sequence = np.broadcast_to(
        model.sequence_tone_process[..., None], (*model.sequence_tone_process.shape, 3)
    )
    yield "upper tone likelihood", upper_sequence, reference["A"][0]
    yield "upper feedback likelihood", model.sequence_feedback, reference["A"][1]
    for index, transition in enumerate(
        (model.sequence_transition, model.phase_transition, model.report_transition)
    ):
        yield "upper transition", transition, reference["B"][index]
    for index, preference in enumerate((model.tone_preference, model.feedback_preference)):
        yield "upper preference logits", preference, reference["C"][index]
    for index, prior in enumerate(
        (model.sequence_process_prior, model.phase_prior, model.report_prior)
    ):
        yield "upper process prior", prior, normalize(reference["D"][index])
    for index, counts in enumerate(
        (model.sequence_initial_counts, model.phase_initial_counts, model.report_initial_counts)
    ):
        yield "upper prior counts", counts, reference["d"][index]
    yield "upper policies", model.policy_controls, reference["V"] - 1
    lower = reference["MDP"]
    yield "lower process likelihood", model.tone_process_likelihood, lower["A"]
    yield "lower transition", model.tone_transition, lower["B"]
    yield "lower process prior", model.tone_process_prior, normalize(lower["D"])
    yield "lower likelihood counts", model.tone_likelihood_counts, lower["a"]
    yield "lower prior counts", model.tone_initial_counts, lower["d"]
    link = reference["link"][0]
    yield "interlevel link", model.tone_link, link


def auditory_points(candidate, reference):
    """Yield labeled, paired arrays in the source axis order and cost convention."""
    yield "uniforms consumed", candidate["random_draws_consumed"], len(reference["uniforms"])
    for new, old, erp in zip(
        candidate["trials"], reference["trials"], reference["waveforms"], strict=True
    ):
        rows = new["trace"]
        for key, value in (
            ("true_sequence", old["s"][0]),
            ("phase", old["s"][1]),
            ("report", old["s"][2]),
            ("upper_tone_outcome", old["o"][0]),
            ("feedback", old["o"][1]),
        ):
            yield key, [r[key] for r in rows], value - 1
        yield (
            "report action probability",
            np.asarray([r["action_probabilities"] for r in rows[:-1]]).T,
            old["P"],
        )
        yield "report actions", [r["report"] for r in rows[1:]], old["u"][2] - 1
        yield "upper R", np.asarray([r["policy_posterior"] for r in rows]).T, old["R"]
        yield "upper F", -np.asarray([r["marginal_free_energy"] for r in rows]).T, old["F"]
        g = -np.asarray([r["expected_free_energy"] for r in rows]).T
        yield "upper G", g, old["G"]
        for slot, row in enumerate(rows):
            active = np.asarray(row["active_policies"], dtype=bool)
            new_g, old_g = g[active, slot], old["G"][active, slot]
            yield "upper G across active policies", new_g - new_g[0], old_g - old_g[0]
        yield "upper gamma", [r["precision"][-1] for r in rows], old["w"]
        yield (
            "upper gamma iterations",
            np.concatenate([r["precision"][1:] for r in rows]),
            old["wn"],
        )
        yield (
            "upper policy iterations",
            np.concatenate([r["policy_posterior_iterations"] for r in rows]).T,
            old["un"],
        )
        yield "upper dopamine projection", new["dopamine"], old["dn"]
        for index, factor in enumerate(AUDITORY_FACTORS):
            yield "upper d", new["state_prior_counts_after"][index], old["d"][index]
            yield "upper X", np.asarray(rows[-1]["state_beliefs"][factor]).T, old["X"][index]
            yield (
                "upper Q",
                np.asarray(rows[-1]["state_iterations"][factor])[-1].transpose(2, 1, 0),
                old["Q"][index],
            )
            for epoch, row in enumerate(rows):
                xn = np.asarray(row["state_iterations"][factor])[1:]
                avg = np.einsum("p,ipts->ist", row["policy_posterior"], xn)
                yield "upper xn", avg, old["xn"][index][:, :, :, epoch]
                vn = np.asarray(row["state_prediction_errors"][factor]).transpose(0, 2, 1)
                yield "upper vn", vn, old["vn"][index][:, :, :, epoch]
        for epoch, (r, lo) in enumerate(zip(rows, old["mdp"], strict=True)):
            yield "lower state", r["tone_process_state"], lo["s"] - 1
            yield "lower outcome", r["tone_index"], lo["o"] - 1
            yield "descending empirical prior", r["linked_tone_prior"], lo["D"]
            yield "ascending soft outcome", r["tone_evidence_upwards"], old["O"][0, epoch]
            yield "lower X", r["tone_probabilities"], lo["X"]
            yield "lower F", -r["tone_marginal_free_energy"], lo["F"]
            yield "lower a", r["tone_likelihood_counts_after"], lo["a"]
            yield "lower d", r["tone_prior_counts_after"], lo["d"]
            yield "lower xn", np.asarray(r["tone_state_iterations"])[1:], lo["xn"]
            yield "lower vn", r["tone_state_prediction_errors"], lo["vn"]
        if np.size(erp["upper"]):
            yield "upper signed ERP", new["upper_erp"], erp["upper"]
            yield "lower signed ERP", new["lower_erp"], erp["lower"]
            samples = len(new["upper_erp"]) // len(rows)
            yield "ERP epoch sizes", np.full(len(rows), samples), erp["epochs"]


def _dense(value):
    """Like `spm_checks.dense`, but also drops singleton axes; the auditory inputs need that."""
    return value.toarray().squeeze() if issparse(value) else np.asarray(value).squeeze()


def compare_auditory(record):
    identifier, seed = record["id"], int(record["seed"])
    model = load_auditory_models()
    native = run_auditory_mmp(
        model,
        seed,
        identifier.removeprefix("auditory-"),
        script_fields=True,
        random_draws=record["uniforms"],
    )
    proof = Checks(identifier, len(record["trials"]), seed)
    discrete = {
        "uniforms consumed",
        "true_sequence",
        "phase",
        "report",
        "upper_tone_outcome",
        "feedback",
        "report actions",
        "lower state",
        "lower outcome",
        "ERP epoch sizes",
    }
    tolerances = {
        "upper G": (1e-6, 1e-13),
        "upper G across active policies": (1e-6, 0),
        "upper gamma": (5e-7, 0),
        "upper gamma iterations": (5e-7, 0),
        "upper dopamine projection": (2e-6, 0),
        "upper vn": (2e-7, 0),
    }
    for label, candidate, expected in auditory_points(native, record):
        atol, rtol = (0, 0) if label in discrete else tolerances.get(label, (1e-8, 0))
        proof.add(label, _dense(candidate), _dense(expected), atol=atol, rtol=rtol)
    return proof.result()


def compare_fitting(data):
    scores = []
    results = []
    for item in data["replays"]:
        parameters = item["parameters"]
        for mode in ("outcome_only", "conditioned"):
            record = item[mode]
            reference = float(item[mode + "_score"])
            proof, likelihood = compare_flat(record, parameters=parameters, scorer=data["actions"])
            proof.add("scored_action_log_likelihood", likelihood, reference)
            result = proof.result()
            result["parameters"] = [float(v) for v in parameters]
            result["spm_score"] = reference
            result["gnn_score"] = likelihood
            result["conditioning"] = (
                "Supply the outcomes and shared uniform draws, sample internal process actions, and score the observed actions"
                if mode == "outcome_only"
                else "Condition on the observed actions and outcomes"
            )
            results.append(result)
        scores.append(
            {
                "parameters": [float(v) for v in parameters],
                "spm_outcome_only": float(item["outcome_only_score"]),
                "spm_conditioned": float(item["conditioned_score"]),
            }
        )
    return results, scores


def compare_optimizer(reference, fitting):
    histories = [flat_history(trial) for trial in trials_in(fitting["generator"])[:8]]
    parameters = list(reference["parameter_names"])
    proof = Checks(f"optimizer-{len(parameters)}", len(histories), int(fitting["seed"]))
    for key in ("observations", "actions"):
        proof.add(f"fitting_input_{key}", np.stack(reference[key]), np.stack(fitting[key]), atol=0)
    native = fit_behavior(
        histories,
        estimate_eta=len(parameters) == 3,
        inference_mode="spm-publication",
        optimizer="spm-newton",
    )
    proof.add("native_converged", native.converged, True, atol=0)
    proof.add(
        "posterior_center",
        native.position,
        [reference["posterior"][key] for key in parameters],
        atol=1e-6,
    )
    proof.add("posterior_covariance", native.covariance, reference["covariance"], atol=1e-6)
    proof.add("variational_log_evidence", native.log_evidence, reference["evidence"], atol=1e-6)
    result = proof.result()
    result["reference_evidence"] = reference["evidence"]
    result["gnn_evidence"] = native.log_evidence
    return result


def compare_bms(reference, seed):
    native = compare_models(reference["evidence"], spm=True)
    proof = Checks("two-model-bms", len(reference["evidence"]), seed)
    for candidate, expected in (
        ("expected_frequencies", "expected"),
        ("exceedance", "exceedance"),
        ("protected_exceedance", "protected"),
        ("omnibus_risk", "omnibus"),
    ):
        proof.add(candidate, native[candidate], reference[expected])
    return proof.result()


def compare_peb(reference, seed):
    fitted = fit_spm_peb(
        reference["positions"],
        np.moveaxis(reference["covariances"], -1, 0),
        reference["design"],
        reference["prior"],
        reference["prior_covariance"],
        log_evidence=reference["log_evidence"],
    )
    proof = Checks("full-peb-and-fixed-reductions", len(reference["positions"]), seed)
    for key, expected in (
        ("mean", reference["coefficients"].T),
        ("covariance", reference["covariance"]),
        ("prior_mean", reference["group_prior"].reshape(fitted["mean"].shape)),
        ("prior_covariance", reference["group_prior_covariance"]),
        ("log_precision", reference["log_precision"]),
        ("free_energy", reference["free_energy"]),
    ):
        proof.add(key, fitted[key], expected, atol=1e-6 if key == "free_energy" else 1e-10)
    for i, mask in enumerate(reference["reduction_keep"]):
        reduced = reduce_spm_peb(fitted, np.asarray(mask, dtype=bool))
        proof.add("reduced_mean", reduced["mean"].ravel(), reference["reduction_means"][:, i])
        proof.add(
            "reduced_covariance", reduced["covariance"], reference["reduction_covariances"][:, :, i]
        )
        proof.add(
            "relative_log_evidence",
            reduced["relative_log_evidence"],
            reference["reduction_log_evidence"][i],
            atol=1e-6,
        )
    return proof.result()


def mat_payload(path):
    content = path.read_bytes()
    return loadmat(BytesIO(content), simplify_cells=True), sha256(content).hexdigest()


def load_reference(directory, suite):
    path = directory / f"{suite}.mat"
    data, digest = mat_payload(path)
    metadata = data["metadata"]
    if (
        metadata["schema"] != 1
        or metadata["author_revision"] != COMPANION_REVISION
        or metadata["spm_revision"] != SPM_REVISION
        or not 0 <= metadata["seed"] <= 2**32 - 1
        or metadata["engine"] not in {"MATLAB", "GNU Octave"}
    ):
        raise ValueError(f"Unrecognized provenance in {path.name}")
    return data, digest


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="directory created by run_spm_reference")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--tapes", type=Path)
    args = parser.parse_args()
    flat, flat_hash = load_reference(args.reference, "flat")
    auditory, auditory_hash = load_reference(args.reference, "auditory")
    fitting, fitting_hash = load_reference(args.reference, "fitting")
    optimizer_cases = [load_reference(args.reference, f"optimizer-{count}") for count in (2, 3)]
    origin = {
        key: flat["metadata"][key]
        for key in ("engine", "runtime", "architecture", "seed", "author_revision", "spm_revision")
    }
    for data in (auditory, fitting, *(case[0] for case in optimizer_cases)):
        if origin != {key: data["metadata"][key] for key in origin}:
            raise ValueError(
                "Reference suites were produced by different engines, sources, or seeds"
            )
    if [record["id"] for record in flat["records"]] != list(FLAT) or [
        record["id"] for record in auditory["records"]
    ] != list(AUDITORY):
        raise ValueError("Unexpected or missing reference cases")
    seed = int(origin["seed"])
    if args.tapes is not None and seed != SEED:
        raise ValueError(f"The shipped uniform catalog uses seed {SEED}")
    inputs = Checks("auditory-input-tensors", 0, seed)
    for field, candidate, expected in auditory_inputs(
        load_auditory_models(), auditory["auditory_input"]
    ):
        inputs.add(field, _dense(candidate), _dense(expected), atol=1e-12)
    flat_results = [compare_flat(record)[0].result() for record in flat["records"]]
    auditory_results = [compare_auditory(record) for record in auditory["records"]]
    fitting_results, scores = compare_fitting(fitting["fit"])
    optimizers = [compare_optimizer(case[0], fitting["fit"]) for case in optimizer_cases]

    def same_runtime(name, label):
        """Load one group witness and require the runtime that produced the trial witnesses."""
        source, digest = mat_payload(args.reference / name)
        if any(
            source["metadata"][key] != origin[key]
            for key in ("engine", "runtime", "spm_revision", "architecture")
        ):
            raise ValueError(f"The {label} uses a different SPM reference runtime")
        return source, digest

    bms_source, bms_hash = same_runtime("bms.mat", "model comparison")
    bms = compare_bms(bms_source, seed)
    peb_source, peb_hash = same_runtime("peb.mat", "group PEB comparison")
    peb = compare_peb(peb_source, seed)
    group_source, group_hash = same_runtime("group.mat", "automated group comparison")
    group = compare_group(group_source, seeds=(seed, 7))
    deterministic = compare_supplement(args.reference / "supplement.mat")
    if (deterministic["engine"], deterministic["engine_version"]) != (
        origin["engine"],
        origin["runtime"],
    ):
        raise ValueError("Deterministic companion witness has an inconsistent engine identity")
    replays = flat_results + auditory_results + fitting_results + optimizers
    if not deterministic["comparisons"] or not replays:
        raise ValueError("The reference witnesses supplied no cases to compare")
    supplement = {
        "passed": all(row["passed"] for row in deterministic["comparisons"]),
        "metrics": {
            row["name"]: {
                "max_abs": row["max_absolute_error"],
                "values": int(np.prod(row["reference_shape"])),
                "atol": deterministic["absolute_tolerance"],
                "rtol": 0,
                "violations": int(not row["passed"]),
            }
            for row in deterministic["comparisons"]
        },
    }
    all_passed = (
        inputs.result()["passed"]
        and supplement["passed"]
        and group["passed"]
        and all(item["passed"] for item in [*replays, bms, peb])
    )
    report = {
        "passed": all_passed,
        "reference": origin,
        "witness_sha256": {
            "flat.mat": flat_hash,
            "auditory.mat": auditory_hash,
            "fitting.mat": fitting_hash,
            "supplement.mat": deterministic["reference_sha256"],
            "optimizer-2.mat": optimizer_cases[0][1],
            "optimizer-3.mat": optimizer_cases[1][1],
            "bms.mat": bms_hash,
            "peb.mat": peb_hash,
            "group.mat": group_hash,
        },
        "auditory_input_tensors": inputs.result(),
        "flat": flat_results,
        "auditory": auditory_results,
        "fitting_replays": fitting_results,
        "fitting_scores": scores,
        "supplement": supplement,
        "optimizers": optimizers,
        "bms": bms,
        "peb": peb,
        "automatic_group": group,
    }
    alternate_names = ("alternate-flat", "alternate-auditory")
    if any((args.reference / f"{name}.mat").exists() for name in alternate_names):
        alternatives = [load_reference(args.reference, name) for name in alternate_names]
        alt_flat, alt_auditory = (case[0] for case in alternatives)
        alternate_seed = int(alt_flat["metadata"]["seed"])
        alternate_origin = {**origin, "seed": alternate_seed}
        if alternate_seed == seed or any(
            {key: data["metadata"][key] for key in origin} != alternate_origin
            for data in (alt_flat, alt_auditory)
        ):
            raise ValueError(
                "Alternate witnesses require one distinct seed and the same source runtime"
            )
        if [case["id"] for case in alt_flat["records"]] != list(FLAT) or [
            case["id"] for case in alt_auditory["records"]
        ] != list(AUDITORY):
            raise ValueError("Unexpected or missing alternate-seed cases")
        alt_data = [compare_flat(record)[0].result() for record in alt_flat["records"]]
        alt_data.extend(compare_auditory(record) for record in alt_auditory["records"])
        all_passed = all_passed and all(result["passed"] for result in alt_data)
        report["passed"] = all_passed
        report["alternate_seed"] = {"seed": alternate_seed, "cases": alt_data}
        report["witness_sha256"].update(
            {
                f"{name}.mat": case[1]
                for name, case in zip(alternate_names, alternatives, strict=True)
            }
        )
    write_json(args.report, report)
    if args.tapes is not None and all_passed:
        write_json(
            args.tapes,
            {
                "reference": origin,
                "witness_sha256": {"flat.mat": flat_hash, "auditory.mat": auditory_hash},
                "scenarios": {
                    case["id"]: np.asarray(case["uniforms"]).reshape(-1).tolist()
                    for case in [*flat["records"], *auditory["records"]]
                    if np.size(case["uniforms"])
                },
            },
        )
    print(
        f"{len(flat_results)} flat, {len(auditory_results)} auditory and {len(fitting_results)} fitting replay cases"
    )
    print(
        f"{len(group['cases'])} automatic group cases at seeds {', '.join(map(str, group['seeds']))}"
    )
    print(f"Comparison {'passed' if all_passed else 'has differences'}")
    return int(not all_passed)


if __name__ == "__main__":
    raise SystemExit(main())
