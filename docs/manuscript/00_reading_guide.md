# Reading guide {#reading-guide .unnumbered}

This laboratory guide follows the discrete active inference tutorial by Smith, Friston, and Whyte [@smith2022tutorial]. It starts with a two-state inference problem, builds an agent that can ask for information, lets the agent learn across trials, and follows the same ideas into hierarchical perception and behavioral model fitting. Each worked example can be read at three levels. Start with the question and figure, inspect the model in Generalized Notation Notation (GNN) [@smekal2023gnn], then open the numerical trace and follow one calculation at a time.

## Follow the course {.unnumbered}

If categorical probability is new, work through the [rain example](#formal-reference) first. The first chapter needs multiplication, division, and logarithms. It also uses expectations, entropy, the Kullback–Leibler divergence, and softmax, which [Appendix A](#formal-reference) defines with small numerical examples. Later chapters introduce arrays, state sequences, and parameter estimation as each becomes useful. Read the lessons in order for a first pass. Each can also be studied independently.

| Lesson | Original tutorial | Run ID |
|:--|:--|:--|
{{CURRICULUM_ROWS}}

: The learning modules in the order of the paper. Page numbers refer to the published PDF. {#tbl:course_map}

For a first hands-on example, start with [@fig:figure_01]. Predict how the posterior changes when you condition on the other outcome, then compare your answer with the [shaded-disc model](../models/perception.md) and the [perception lab](#gnn-lab-perception). In later labs, write down the variable, its axes, and the quantities you will hold fixed before you edit a model copy. The [module registry](../lessons.json) lists the objectives and scenarios. [Appendix G](#software-reproducibility) gives the commands and where to find each result.

## Read the figures and traces {.unnumbered}

The first four numbered figures are the opening comparisons. The other eighteen follow the tutorial. Use the source labels in the chapter text and coverage ledger to find the corresponding tutorial figures. For example, [@fig:figure_05] reconstructs source Figure 5.

This build contains {{NUMBERED_FIGURES}} numbered figures, {{TRACE_DOWNLOADS}} trace files, and {{TABLE_DOWNLOADS}} exported tables. Use a caption to identify the plotted quantity, then find the matching figure ID in the [coverage ledger](../coverage.json). Its `validation` field describes the basis for comparison. An analytic figure evaluates a stated calculation. A controlled-input run reuses specified inputs or observation paths. A seeded replication draws a reproducible history in the source's design. At the course seed its draws are the archived uniforms from the reference run, and the scenario record's `random_source` field reads `archived-reference-draws`. Any other seed gives `seeded-generator` and a fresh history. Calculations that ignore the seed record `none`. An original diagram draws structure or relationships. A derivation entry, used for equations and tables, restates or rederives the source's formula. An independent-implementation entry names one of the authors' companion scripts whose calculation this course implements separately. The SPM reference entry for [@fig:figure_17] points to an end-to-end comparison. The [parity appendix](#numerical-parity) identifies the quantities, matching inputs, and tolerances used in comparisons with the pinned SPM solver in Octave [@smith2021companion].

Open the [hint-first trace](../traces/explore-averse.jsonl) beside [@fig:figure_08]. On trial 1, step 1, start with `policy_before_choice`. Use `action_probabilities` to see which action is favored, then read `action` and `observed_modalities`. The `policy_posterior` includes the resulting observation. Each JSON Lines record is a complete JSON object. When reading a state array, keep the observation time, the represented epoch, the policy, and any update iteration separate. One seed gives a reproducible example. Estimating variation across histories requires independent runs.

Use the [notation guide](#notation) for symbols, the [equation crosswalk](#equations) for the paper's formula numbers, and the [source concordance](#source-fidelity) to locate each figure's model and trace. The [downloads section](#downloads) links the bundle's evidence files. The pinned GNN extractor reads the model declarations and checks that every likelihood, transition, and prior is a normalized distribution. The numerical adapter then checks named dimensions before inference [@gnn].

## Read the sources behind the methods {.unnumbered}

- For [policy inference](#explore-exploit), Da Costa and colleagues derive the discrete-state formulation, including how posterior beliefs and prior preferences enter policy selection [@dacosta2020synthesis].
- For [state messages](#pomdp), Parr and colleagues compare mean-field, Bethe, and marginal approximations. Their examples explain why different updates can give different beliefs under the same model. The [neural process chapter](#neural-process) follows a candidate mapping from such calculations to neural activity [@parr2019messages; @friston2017process].
- For the [auditory model](#auditory), Bekinschtein and colleagues used an experimental design that varied surprise within a tone sequence and surprise across sequences. The tutorial simulates a four-tone version and compares projected activity across two schedules [@bekinschtein2009auditory; @smith2022tutorial, pp. 39–44].
- For [behavioral fitting](#fitting), protected exceedance concerns model frequencies across participants. Parametric empirical Bayes estimates effects on parameters while propagating first-level uncertainty. These answer separate questions about the same experiment [@rigoux2014bms; @friston2016peb].

## License and reuse {#license-and-reuse .unnumbered}

{{CITE_AS}} The source, with the commands that rebuild every result, is at [github.com/ActiveInferenceInstitute/Step_By_Step_Active_Inference]({{REPOSITORY_URL}}). The course text, models, figures, tables, traces, and summaries are licensed under [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International](../LICENSE-CONTENT) ({{CONTENT_LICENSE}}): you may share and adapt them for noncommercial purposes if you give credit and release adaptations under the same license. The software that produces them is licensed under the [GNU General Public License, version 2 or later](../LICENSE) ({{CODE_LICENSE}}). Both license texts are in the bundle.

These licenses cover the course's own text, models, and figures. The source tutorial [@smith2022tutorial] is published under CC BY-NC-ND 4.0 and remains its authors' work, as do the authors' companion scripts [@smith2021companion]. The files in `spm-witnesses/` are numerical outputs of those scripts and SPM12, archived for verification.
