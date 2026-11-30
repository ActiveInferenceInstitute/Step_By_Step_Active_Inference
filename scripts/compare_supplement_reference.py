"""Compare a captured companion-script MAT fixture with native GNN outputs."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from step_by_step.appendix import appendix_static_script, run_appendix
from step_by_step.gnn_models import load_model, observed_outcomes, stochastic
from step_by_step.inference import bayes_update, variational_free_energy
from step_by_step.supplement import (
    message_passing_script,
    novelty,
    paper_hint_precision,
    policy_costs,
    prediction_error,
)

ABSOLUTE_TOLERANCE = 5e-13


def compare(reference_path: Path) -> dict:
    reference = loadmat(reference_path, simplify_cells=True)
    suite = reference["suite"]
    comparisons = []

    def check(name, expected, actual):
        expected = np.asarray(expected)
        actual = np.asarray(actual)
        same_shape = expected.shape == actual.shape and expected.size > 0
        max_error = float(np.max(np.abs(expected - actual))) if same_shape else None
        comparisons.append(
            {
                "name": name,
                "reference_shape": list(expected.shape),
                "native_shape": list(actual.shape),
                "max_absolute_error": max_error,
                "passed": max_error is not None
                and np.isfinite(max_error)
                and max_error <= ABSOLUTE_TOLERANCE,
            }
        )

    model = load_model("perception_figure3")
    prior = stochastic(model, "D", (2,))
    likelihood = stochastic(model, "A", (2, 2))[observed_outcomes(model)[0]]
    exact, evidence = bayes_update(prior, likelihood)
    check("vfe.posterior", suite["vfe"]["posterior"], exact)
    check("vfe.evidence", suite["vfe"]["evidence"], evidence)
    check("vfe.initial", suite["vfe"]["initial"], variational_free_energy(prior, prior, likelihood))
    check("vfe.minimum", suite["vfe"]["minimum"], variational_free_energy(exact, prior, likelihood))

    check(
        "novelty",
        suite["novelty"],
        [row["parameter_information"] for row in novelty()["trace"]],
    )
    precision = paper_hint_precision()["trace"]
    check("precision.gamma", suite["precision"]["gamma"], [row["gamma_after"] for row in precision])
    check(
        "precision.policies",
        suite["precision"]["posterior"],
        np.asarray([row["policy_posterior"] for row in precision]).T,
    )
    state = next(
        row
        for row in prediction_error()["trace"]
        if row["method"] == "supplement-softmax-transpose"
    )
    check("state_error.posterior", suite["state_error"]["posterior"], state["posterior"])
    check("state_error.error", suite["state_error"]["error"], state["prediction_error"])
    check(
        "state_error.depolarization",
        suite["state_error"]["depolarization"],
        state["depolarization"],
    )
    costs = policy_costs()["trace"]
    check("policy_costs.risk", suite["risk"], [row["risk"] for row in costs])
    check("policy_costs.ambiguity", suite["ambiguity"], [row["ambiguity"] for row in costs])

    script_static = [row["posterior"] for row in appendix_static_script()["trace"]]
    paper_static = [row["posterior"] for row in run_appendix("appendix-static-exercise")["trace"]]
    check("appendix.static_script", suite["static_posterior"], script_static)
    check(
        "appendix.dynamic_final",
        suite["dynamic_posterior"].T,
        [
            row["posterior"]
            for row in run_appendix("appendix-hmm-exercise")["trace"]
            if row["t"] == 2
        ],
    )

    message_rows = message_passing_script()["trace"]
    simultaneous = [row["posterior"] for row in message_rows if row["protocol"] == "all-observed"]
    sequential = [row for row in message_rows if row["protocol"] == "sequential"]
    check(
        "message_passing.all_observed",
        suite["all_observed"],
        np.asarray(simultaneous).reshape(-1, 2, 2).transpose(0, 2, 1),
    )
    check(
        "message_passing.sequential_posterior",
        suite["sequential"]["posterior"],
        np.asarray([row["posterior"] for row in sequential])
        .reshape(2, -1, 2, 2)
        .transpose(1, 3, 2, 0),
    )
    check(
        "message_passing.sequential_prediction_error",
        suite["sequential"]["error"],
        np.asarray([row["prediction_error"] for row in sequential])
        .reshape(2, -1, 2, 2)
        .transpose(3, 1, 0, 2),
    )

    with reference_path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    return {
        "reference_sha256": digest,
        "engine": reference["engine"],
        "engine_version": reference["engine_version"],
        "spm": reference["spm_name"],
        "spm_revision": str(reference["spm_release"]),
        "absolute_tolerance": ABSOLUTE_TOLERANCE,
        "comparisons": comparisons,
        "appendix_static_exact_paper_posterior": paper_static,
        "appendix_static_script_posterior": script_static,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.reference)
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    passed = sum(row["passed"] for row in result["comparisons"])
    print(f"{passed}/{len(result['comparisons'])} deterministic companion comparisons passed")
    return 0 if passed == len(result["comparisons"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
