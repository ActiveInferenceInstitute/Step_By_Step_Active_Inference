# GNN conformance

[Step by Step Active Inference](../docs/README.md) uses the GNN parser and extractor to check the course models and supply their state-space arrays to the runnable scenarios.

The dependency source in [`pyproject.toml`](../pyproject.toml) pins [GNN v5.4.0](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/releases/tag/v5.4.0) at [`e2bba8ae2bb5c656558a59cfa5927229f3f4e436`](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/tree/e2bba8ae2bb5c656558a59cfa5927229f3f4e436). [`uv.lock`](../uv.lock) records that revision. The 17 authored model files live under [`models/`](../models/).

From a clean, committed checkout, run the repository's [local CI gate](../docs/development/local-ci.md#run-the-checks).

```sh
scripts/local_ci.sh
```

The gate runs `gnn validate --strict` on every `models/*.md` file and runs `step-by-step validate` to check the extracted model arrays and course catalogs. After `uv sync --locked`, this command checks a single model's GNN syntax and structure.

```sh
uv run --locked gnn validate --strict models/perception.md
```

Local CI receipts identify the tested commit and tree. The [published course bundle](https://github.com/ActiveInferenceInstitute/Step_By_Step_Active_Inference/releases/tag/v1.0.0) carries its own build and archived witness evidence. The [release checks](../docs/development/local-ci.md#reproduce-the-archived-reports) cover that separate publication workflow.
