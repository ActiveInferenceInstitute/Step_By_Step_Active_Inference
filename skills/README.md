# Active Inference Skills for Step_By_Step_Active_Inference

Use this portable bundle to choose a procedure and record what its result supports.

| Skill | Observable output | Role |
| --- | --- | --- |
| [Choose a learning path](aii-choose-learning-path/SKILL.md) | Short lesson sequence with exact source links | Task skill |
| [Run a discrete perception model](aii-discrete-perception/SKILL.md) | Hand-calculated prior-times-likelihood update | Task skill |
| [Explain policy selection and exploration](aii-explain-policy-selection/SKILL.md) | Policy comparison with a scope and sign convention | Task skill |
| [Validate a GNN model](aii-validate-gnn/SKILL.md) | Strict parser and type-check diagnostics | Task skill |

## Choose a workflow

- [repo-1477370021](https://github.com/ActiveInferenceInstitute/Step_By_Step_Active_Inference/blob/30c25a2a730e639c97858b286b447e9e711d46cd/catalog/lessons.json) uses `unspecified runtime`. Catalogue status `reference`. Documentary route.
- [step-by-step-policy-precision](https://github.com/ActiveInferenceInstitute/Step_By_Step_Active_Inference/blob/30c25a2a730e639c97858b286b447e9e711d46cd/catalog/lessons.json) uses `local`. Catalogue status `pass`. Recorded run IDs `step-by-step-policy-trace`.
- [step-by-step-shaded-disc](https://github.com/ActiveInferenceInstitute/Step_By_Step_Active_Inference/blob/30c25a2a730e639c97858b286b447e9e711d46cd/catalog/lessons.json) uses `local`. Catalogue status `pass`. Recorded run IDs `step-by-step-shaded-disc`.

The source links identify reviewed procedures. Check the runtime, input and revision listed by the route before using a retained check as evidence. Record a new observation separately.

## Install or refresh

Use the [pinned Active Inference Skills source](https://github.com/ActiveInferenceInstitute/aii-active-inference-skills/tree/a51b4323f4aab07011948cb223203b9410a256e5) with Python 3.14 or 3.15. Set the source and destination to your checkouts. Review the dry run before installing in a project.

```sh
skills_source=/path/to/aii-active-inference-skills
project=/path/to/agent-project
test "$(git -C "$skills_source" rev-parse HEAD)" = "a51b4323f4aab07011948cb223203b9410a256e5" && \
PYTHONPATH="$skills_source/src" python3.14 -m aii_skills export \
  --target codex --out "$project" --repository ActiveInferenceInstitute/Step_By_Step_Active_Inference --dry-run
```

For Claude Code use `--target claude`. For Markdown that can be read without agent discovery use `--target portable`. An existing managed installation can be upgraded after inspecting conflicts. A fresh export to an empty staging directory gives an independent copy for comparison.

The [selection receipt](repository-selection.json) records the host baseline, source revision, closure and route evidence. The [install manifest](.aii-skills-install.json) maps files to SHA-256 hashes. Each skill directory carries its own license and notices.
