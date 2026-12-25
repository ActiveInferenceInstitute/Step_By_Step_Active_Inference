# Contributing

This guide is for someone changing the course, its models, or its software. Readers of the course need only the [README](../../README.md).

## Find your way around

| Path | What it holds |
|:--|:--|
| `models/` | The authored GNN files. Every calculation reads its arrays from one of them. |
| `src/step_by_step/` | The package. `cli.py` is the command line, `simulations.py` and `hierarchy.py` run the tasks, `inference.py` holds the message passing, `fitting.py` and the `spm_*` modules fit behavior, `plots_*.py` draw the figures, and `compare.py` reports what an edited run changed. |
| `catalog/` | `scenarios.json` names each runnable scenario and its seed. `coverage.json` ties every figure, table, equation and exercise of the source tutorial to scenarios and built files. `lessons.json` groups scenarios into the course modules. The `spm-*.json` files are the archived reference comparisons. |
| `docs/manuscript/` | Four opening pages in the declared order, followed by numbered chapters, with `config.yaml`, `notation.json` and `references.bib`. |
| `scripts/` | `local_ci.sh`, the manuscript renderer, the reference comparators (`compare_spm_*.py`) and the Octave runners that produced the archived witnesses (`run_spm_*.m`). |
| `tests/` | The test suite. Tests run real scenarios and real files. |
| [`docs/`](../README.md) | This guide, the [local CI guide](local-ci.md) and the [numerical parity notes](../reproducibility/numerical-parity.md). |

## Check a change

```sh
uv sync --locked
uv run --locked ruff check src tests scripts
uv run --locked ruff format --check src tests scripts
uv run --locked pytest -q
uv run --locked step-by-step validate
```

Hosted GitHub Actions runs the default gate on pushes and pull requests to `main`. Commit, then run `scripts/local_ci.sh` before you share the change; it checks the committed revision, so it refuses a checkout with uncommitted changes. The [local CI guide](local-ci.md) covers the hosted boundary and release options.

A change to prose, figures or packaging must leave the numerical outputs alone. The reference comparisons in `catalog/` are compared byte for byte, and two scientific builds of one commit must be identical. If a change is meant to alter a number, say so in the commit message and explain which comparison moved.

## Add a model

1. Write `models/<name>.md`. Keep the axis order in the `StateSpaceBlock` comments, because scenarios bind arrays by name and shape.
2. Run `uv run --locked gnn validate --strict models/<name>.md`.
3. Read it in code through `load_model` in `gnn_models.py`, and take arrays with `tensor` or `stochastic` so that a wrong shape or an unnormalized column fails with the model and array named.

`step-by-step validate` applies the `gnn validate --strict` checks to every file in `models/` and then extracts it with probability checks on, so a model that fails either one fails the gate. A model with a three-axis transition array declares `B_tensor_order: next_previous_action` under `ModelParameters`, so the layout does not rest on a comment.

## Add a scenario

A scenario is checked from several sides, and `step-by-step validate` fails until they agree.

1. Add the calculation to the dispatch. Trial simulations go in `SCENARIOS` in `simulations.py`, with an entry in `MODEL_OVERRIDES` if a learner may pass `--model`. Closed-form calculations go in the `STATIC`, `DYNAMIC` or `SUPPLEMENT` tables.
2. Add the same identifier to `catalog/scenarios.json` with a title, a seed and a `validation` category. The catalog must equal the dispatch set exactly.
3. Assign it to at least one module in `catalog/lessons.json`. Every scenario must belong to a lesson.
4. List it under the `coverage.json` entries it supports. Entries of kind `supplement` are open-ended. Every other entry must be one of the source tutorial's figures, tables, equations or exercises.
5. A scenario that replays the reference run's random draws also needs its tape in `catalog/spm-uniforms.json`, which `scripts/compare_spm_reference.py --tapes` writes from the witnesses.
6. Add a test that runs it and checks a value you can justify independently.

A scenario returns trace records and summary rows. `step-by-step run` writes them as `traces/<id>.jsonl` and `summaries/<id>.csv`, and `step-by-step compare` reads those two files, so no extra work is needed for the labs.

## Change the course text

Chapters stay light on code. Commands belong in [Appendix G](../manuscript/87_software_reproducibility.md), and a test checks every `step-by-step` command in the README and in Appendix G against the command line and the catalogs. Values that a build computes reach the text through `{{NAME}}` variables filled by `scripts/render_manuscript.py`. Check the [opening pages](../manuscript/README.md#how-to-read-the-opening-pages) in both editions. The order in `paper.frontmatter` must agree with the plot sequence and the renderer’s `OPENING` list. The renderer checks every opening image in PDF and HTML. Use `rendering.front_matter_figure_height_fraction` for those pages, `rendering.cover_height_fraction` for the cover and `rendering.figure_height_fraction` for the body.

## Refresh the reference comparisons

The four `catalog/spm-*.json` files are the reports of the two comparators run against the archived witnesses. The [numerical parity notes](../reproducibility/numerical-parity.md) give the commands. After an intended change, write the comparator's `--report`, `--tapes` and `--inputs` outputs over the files in `catalog/`, and review the diff value by value before committing. Producing new witnesses needs GNU Octave and the pinned SPM and companion-script revisions named in those notes.

## Release

1. Set the same version in `pyproject.toml`, `docs/manuscript/config.yaml`, `CITATION.cff`, and the `step-by-step-gnn` entry of `uv.lock`. A test fails if they disagree, and `uv run --locked` refuses a lock that does not match `pyproject.toml`.
2. Reserve the version's DOI on a new-version draft of the Zenodo record, and write it to `publication.doi` in `docs/manuscript/config.yaml`, to `doi` in `CITATION.cff`, and to the README's citation line. A test fails if they disagree. The renderer prints the DOI and the license line on the PDF cover and at the top of the HTML edition. It refuses to finish without the license line, and the test keeps the DOI in place.
3. Commit, then run `scripts/local_ci.sh --witnesses DIR --render` with `TEMPLATE_ROOT` set. Keep the receipt and the packaged `<commit>.zip`.
4. Integrate the commit, tag it `v<version>`, and attach the archive to a GitHub release as `step-by-step-gnn.zip`.
5. Download the published asset and compare its SHA-256 with the packaged file.
6. Upload the PDF and the archive to the Zenodo draft, compare the checksums, and publish it. Publishing a Zenodo record cannot be undone.

The built bundle records the version and the revision in `artifacts.json`.
