# Course manuscript

Start with the [reading guide](00_reading_guide.md) and [notation](05_notation.md). The numbered files supply the authored chapters for both editions. Figures, tables, traces, and generated values are built from the locked GNN environment and linked from the bundle.

| Study route | Chapters |
| --- | --- |
| Foundations | [Beliefs and free energy](10_beliefs_and_free_energy.md) · [Explore–exploit model](20_explore_exploit_model.md) · [Policy inference](30_policy_inference.md) |
| Process models | [Learning and neural readouts](40_learning_and_neural_readouts.md) · [Neural process theory](45_neural_process_theory.md) · [Hierarchical perception](50_hierarchical_perception.md) |
| Behavioral fitting | [Fit behavior](60_fit_behavior.md) · [Synthesis](65_synthesis.md) |
| Reference and exercises | [Formal reference](70_formal_reference.md) · [Worked exercises](80_worked_exercises.md) · [Equation crosswalk](82_equation_crosswalk.md) · [Appendix equation crosswalk](83_appendix_equation_crosswalk.md) |
| Reproduction | [Source fidelity](85_source_fidelity.md) · [Numerical parity](86_numerical_parity.md) · [Software reproduction](87_software_reproducibility.md) |

The [build instructions](../../README.md#build-the-manuscript) use pinned `docxology/template` to render PDF and HTML. [Configuration](config.yaml), the [notation registry](notation.json), the [preamble](preamble.md), and [references](references.bib) are the shared inputs. A built bundle carries its own `manuscript/` directory so chapter links resolve beside the generated artifacts. The [local CI guide](../development/local-ci.md) records the checks required for a release.
