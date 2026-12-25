# AGENTS.md — Step-by-Step Active Inference

Guidance for agents and contributors. Start with the [README](README.md) and the
[contributing guide](docs/development/contributing.md), which maps the tree.

## Gate

The merge and release gate is [`scripts/local_ci.sh`](scripts/local_ci.sh), run
on a committed, clean checkout; it refuses uncommitted changes and writes a
receipt naming the commit. Hosted GitHub Actions
(`.github/workflows/ci.yml`) invokes the same script on pushes and pull requests
to `main` for the default arms; the release-only `--witnesses` and `--render`
arms remain local because they need the archived witness directory and pinned
renderer tools. See the [local CI guide](docs/development/local-ci.md) for those
options. For a quick loop before committing, use the commands under
"Check a change" in the contributing guide.

## Invariants

- **Interpreter:** CPython 3.14 (`.python-version`; `requires-python = ">=3.14,<3.15"`).
- **GNN pin:** the parser comes from the uv git source in `pyproject.toml`
  (see [`.github/GNN.md`](.github/GNN.md)). When the revision moves, relock and
  update the `@misc{gnn}` entry in `docs/manuscript/references.bib`;
  `tests/test_documented_commands.py` requires the source, the lock and the
  citation to agree.
- **Numbers:** prose, figure and packaging changes must leave numerical outputs
  unchanged. The reference comparisons in `catalog/spm-*.json` are compared byte
  for byte and two builds of one commit must be identical. A change meant to move
  a number says so in its commit message.
- **Models:** every calculation reads its arrays from a GNN file under `models/`;
  every model must pass `gnn validate --strict`.
- **Documented commands:** every `step-by-step` command shown in `README.md`,
  the contributing guide and the software-reproducibility chapter must parse
  (`tests/test_documented_commands.py`).
- **Licences by directory:** code in `src/`, `scripts/`, `tests/` and packaging is
  GPL-2.0-or-later ([`LICENSE`](LICENSE)); course content in `models/`,
  `catalog/`, `docs/` and the README is CC BY 4.0
  ([`LICENSE-CONTENT`](LICENSE-CONTENT)). The source tutorial remains its
  authors' work under its own licence.
