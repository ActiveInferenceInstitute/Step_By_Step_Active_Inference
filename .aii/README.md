# .aii — InstituteOS sidecar

This folder is the committed InstituteOS sidecar for **`ActiveInferenceInstitute/Step_By_Step_Active_Inference`**.
It records curated institutional metadata that the GitHub
API cannot provide — identity, category, maturity, ecosystem relations, key artifacts,
provenance, and portable tasks — so InstituteOS can federate a unified view across
Institute repositories without touching this project's own content. The schema is
`aii-sidecar/v1`.

## Contents

| File | Purpose |
| --- | --- |
| [`config.yaml`](config.yaml) | Machine-readable metadata; the single source of truth. |
| [`docs/`](docs/README.md) | Sidecar documents: the [`README.md`](docs/README.md) · [`AGENTS.md`](docs/AGENTS.md) folder guides, and [`INTEGRATION.md`](docs/INTEGRATION.md) — how this repository is federated, validated, and operated through InstituteOS. |
| [`README.md`](README.md) · [`AGENTS.md`](AGENTS.md) | Human and agent guidance for this folder. |

## Repository profile

| Field | Value |
| --- | --- |
| Repository | `ActiveInferenceInstitute/Step_By_Step_Active_Inference` |
| Category | `education` |
| Status | `active` |
| Maturity | `released` |
| License | `GPL-2.0-or-later` |
| Default branch | `main` |
| Homepage | — |
| Tags | `active-inference`, `education`, `gnn`, `course`, `python` |

## Capabilities

- python-package
- tested
- gnn
- education
- publication

## Portable tasks

| Task | Command | Working directory | Description |
| --- | --- | --- | --- |
| `validate` | `uv run --locked step-by-step validate` | `.` | Validate the course installation as documented in the README. |
| `local-ci` | `scripts/local_ci.sh` | `.` | Run the repository local CI gate on a committed, clean checkout. |

## Links

- **doi:** <https://doi.org/10.5281/zenodo.24664985>
- **github:** <https://github.com/ActiveInferenceInstitute/Step_By_Step_Active_Inference>

## Validate

The authoritative validator ships in the private `aii-platform` kernel:

```bash
python -m aii_platform.aii_sidecar.validate <repo> --completeness
python -m aii_platform.aii_sidecar docs <repo> --overwrite
python -m aii_platform.aii_sidecar.run <repo> --list
```

If the private environment is unavailable, review `config.yaml` as plain YAML and
check that every declared path exists in the repository.
