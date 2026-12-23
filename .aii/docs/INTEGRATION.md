# InstituteOS integration — Step_By_Step_Active_Inference

## Identity

| Field | Value |
| --- | --- |
| Repository | `ActiveInferenceInstitute/Step_By_Step_Active_Inference` |
| Affiliation | `institute` |
| Category | `education` |
| Status | `active` |
| Maturity | `released` |
| Steward | Active Inference Institute |
| Default branch | `main` |
| Current release | 1.0.0 |
| License | `GPL-2.0-or-later` |
| Citation | Step-by-Step Active Inference - A modular course in Generalized Notation Notation (1.0.0). |

## Federation

| Setting | Value |
| --- | --- |
| Dashboard mode | `repos` |
| Analytics | `true` |
| Dashboard | `true` |
| Sync policy | `pull` |
| Registries | — |
| Tags | active-inference, education, gnn, course, python |

## Ecosystem relations

| Repository | Relation | Note |
| --- | --- | --- |
| `ActiveInferenceInstitute/InstituteOS` | `referenced-by` | Federated via the InstituteOS .aii manifest. |
| `ActiveInferenceInstitute/Generalized_Notation_Notation` | `depends-on` | Pins GNN v6.0.0 at 574a43ed through the uv git source recorded in uv.lock. |

## Key artifacts

| Path | Kind | Description |
| --- | --- | --- |
| `README.md` | `doc` | Course overview and first-model run instructions. |
| `AGENTS.md` | `doc` | Agent guidance and the local gate contract. |
| `CITATION.cff` | `citation` | Citation metadata. |
| `LICENSE` | `doc` | GPL-2.0 license for the software. |
| `LICENSE-CONTENT` | `doc` | CC BY 4.0 license for the course content. |
| `pyproject.toml` | `code` | Python package configuration and the pinned GNN source. |
| `src` | `code` | Software package behind the step-by-step command. |
| `models` | `data` | Authored GNN models read by the lessons. |
| `catalog` | `data` | Coverage, lesson and reference registries. |
| `docs` | `doc` | Documentation tree. |
| `docs/manuscript` | `publication` | Authored manuscript source. |
| `tests` | `test` | Test suite. |
| `scripts` | `code` | Local CI, build and lesson tooling. |

## Portable tasks

| Task | Command | Working directory | Description |
| --- | --- | --- | --- |
| `validate` | `uv run --locked step-by-step validate` | `.` | Validate the course installation as documented in the README. |
| `local-ci` | `scripts/local_ci.sh` | `.` | Run the repository local CI gate on a committed, clean checkout. |

## Validation

```bash
python -m aii_platform.aii_sidecar.validate <repo> --completeness
python -m aii_platform.aii_sidecar docs <repo> --overwrite
python -m aii_platform.aii_sidecar.run <repo> --list
```

The sidecar is valid when `validate` prints `OK` and reports no missing artifact,
manifest, link, or declared-doc path. Completeness is a curation target, not a
runtime requirement.

## Data boundary

This sidecar carries metadata only. It does not grant execution permission, does not
replace the repository's own documentation, and must not be used to move private
content into a public repository. Task execution is limited to trusted checkouts.
