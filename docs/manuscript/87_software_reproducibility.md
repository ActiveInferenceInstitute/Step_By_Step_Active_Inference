# Appendix G. Software and reproducibility {#software-reproducibility .unnumbered}

Use this supplement to run the models, repeat the labs, or rebuild the manuscript. The [reading guide](#reading-guide) gives the lesson sequence. The [download index](#downloads) links the vector figures, models, traces, tables, and reference comparisons for readers using the extracted bundle.

## G.1. Set up the checkout and run a module {#software-setup .unnumbered}

The commands run in a source checkout. Links to traces, summaries, and models open the copies archived in the extracted bundle, which serve as the baselines. Install uv and use the source revision recorded in the edition’s `artifacts.json`. Run the commands from the root of the source checkout. [uv installation](https://docs.astral.sh/uv/getting-started/installation/)

```sh
uv python install 3.14
uv sync --locked
uv run --locked step-by-step validate
uv run --locked step-by-step lesson
uv run --locked step-by-step lesson foundations --output output/foundations
```

The last command runs the first module and writes `output/foundations/summaries/perception.csv` alongside its traces and GNN snapshots. Use the [module registry](../lessons.json) to find other module IDs. The explore–exploit module runs both reported choices and the five-policy precision example.

```sh
uv run --locked step-by-step lesson explore-exploit \
  --output output/explore-exploit-lesson
uv run --locked step-by-step list
```

Each run requires an output path that does not exist yet. An edited model keeps the variable names, array shapes, and category order of the model it replaces. `gnn validate --strict` checks the required sections, the variable and connection syntax, and declared array shapes. It does not test probabilities. The run repeats those checks and then tests the normalization of every likelihood, transition, and prior, the shapes its scenario expects, and the observation indices. A normalization error names the line of the model that caused it. A model override saves the edited source in `models/` and the parser’s graph and input arrays in `compiled-models/`. The scenario record in `scenarios/` links them to the seed and output. Use a CSV summary to find a trial or participant, then inspect its detailed records in the JSONL trace. Keep the extracted bundle’s directory layout so links from HTML resolve.

## G.2. Run the six GNN labs {#software-labs .unnumbered}

Make each change described in the linked lab to a working copy. The baseline sources and archived traces are linked beside the questions and answers in the chapters.

### Lab 1. Condition on another observation {#software-lab-perception .unnumbered}

The [perception lab](#gnn-lab-perception) first reads an extracted model and then changes the observed category.

```sh
mkdir -p output/gnn-labs
cp models/perception.md output/gnn-labs/disc.md
uv run --locked gnn validate --strict output/gnn-labs/disc.md
uv run --locked gnn extract --strict output/gnn-labs/disc.md \
  > output/gnn-labs/disc.json
```

After editing `ObservedOutcomes` in the copy, run the unedited scenario and the edited model, then compare the two runs.

```sh
uv run --locked step-by-step run --scenario perception \
  --output output/gnn-labs/disc-baseline
uv run --locked step-by-step run --scenario perception \
  --model output/gnn-labs/disc.md --output output/gnn-labs/disc-run
uv run --locked step-by-step compare \
  output/gnn-labs/disc-baseline output/gnn-labs/disc-run
```

`compare` takes the baseline directory first. It prints the model lines you edited, each summary cell that moved with its old and new value, and the names of the trace fields that differ in each record. Differences at the level of floating-point rounding are left out. Add `--field NAME` to print both values of a trace field, and `--all` when the list is cut short. The same command closes every lab below. Check the report against `summaries/perception.csv` inside `disc-run`.

### Lab 2. Change the transition {#software-lab-message-passing .unnumbered}

Prepare a copy for the [message-passing lab](#gnn-lab-message-passing).

```sh
mkdir -p output/gnn-labs
cp models/message_passing.md output/gnn-labs/switch.md
```

Edit `B` in the copy, then validate and run it beside an unedited baseline.

```sh
uv run --locked gnn validate --strict output/gnn-labs/switch.md
uv run --locked step-by-step run --scenario hmm \
  --output output/gnn-labs/switch-baseline
uv run --locked step-by-step run --scenario hmm \
  --model output/gnn-labs/switch.md --output output/gnn-labs/switch-run
```

```sh
uv run --locked step-by-step compare \
  output/gnn-labs/switch-baseline output/gnn-labs/switch-run
```

Find `exact_smoother_state_1` in the summary section of the report. Read `traces/hmm.jsonl` under each run directory for the approximate message sequence.

### Lab 3. Change the prior over policies {#software-lab-policies .unnumbered}

Prepare a copy for the [policy lab](#gnn-lab-policies).

```sh
mkdir -p output/gnn-labs
cp models/explore_exploit.md output/gnn-labs/habit.md
```

Edit `E` in the copy, then validate and replay it.

```sh
uv run --locked gnn validate --strict output/gnn-labs/habit.md
uv run --locked step-by-step run --scenario explore-averse \
  --output output/gnn-labs/habit-baseline
uv run --locked step-by-step run --scenario explore-averse \
  --model output/gnn-labs/habit.md --output output/gnn-labs/habit-run
```

```sh
uv run --locked step-by-step compare \
  output/gnn-labs/habit-baseline output/gnn-labs/habit-run \
  --field policy_before_choice --field expected_free_energy
```

Read the lines for the first record of `traces/explore-averse.jsonl`. The report prints both `policy_before_choice` vectors there and no `expected_free_energy`, because a field that did not change in a record is not listed for it.

### Lab 4. Change the starting concentration {#software-lab-learning .unnumbered}

Prepare a copy for the [learning lab](#gnn-lab-learning).

```sh
mkdir -p output/gnn-labs
cp models/explore_exploit.md output/gnn-labs/concentration.md
```

Edit `d_context` in the copy, then run the same scenario as the baseline.

```sh
uv run --locked gnn validate --strict output/gnn-labs/concentration.md
uv run --locked step-by-step run --scenario learning-rs3 \
  --output output/gnn-labs/concentration-baseline
uv run --locked step-by-step run --scenario learning-rs3 \
  --model output/gnn-labs/concentration.md \
  --output output/gnn-labs/concentration-run
```

```sh
uv run --locked step-by-step compare \
  output/gnn-labs/concentration-baseline output/gnn-labs/concentration-run
```

Read the first two rows of `summaries/learning-rs3.csv` in the report. Both runs use the cataloged seed, so the two concentration settings meet the same stream of draws.

### Lab 5. Change the sequence schedule {#software-lab-hierarchy .unnumbered}

Prepare a copy of the upper model for the [hierarchy lab](#gnn-lab-hierarchy).

```sh
mkdir -p output/gnn-labs
cp models/auditory_hierarchy.md output/gnn-labs/sequence.md
```

Edit `ScheduleStandard` in the copy. Identify the edited model as the upper level.

```sh
uv run --locked gnn validate --strict output/gnn-labs/sequence.md
uv run --locked step-by-step run --scenario auditory-standard \
  --output output/gnn-labs/sequence-baseline
uv run --locked step-by-step run --scenario auditory-standard \
  --model output/gnn-labs/sequence.md --model-role upper \
  --output output/gnn-labs/sequence-run
```

```sh
uv run --locked step-by-step compare \
  output/gnn-labs/sequence-baseline output/gnn-labs/sequence-run \
  --field tone --field tone_evidence_upwards
```

The report labels each trace record with its trial and epoch. Find trial 10, epoch 4 and read its `tone` and `tone_evidence_upwards` fields.

### Lab 6. Refit one history under two hypotheses {#software-lab-fitting .unnumbered}

Use the same demonstration participant in both runs of the [fitting lab](#gnn-lab-fitting). The extraction below retains the CSV header and the participant's decisions.

```sh
uv run --locked step-by-step run --scenario fitting \
  --output output/gnn-labs/fitting-data
awk -F, 'NR == 1 || $1 == "demo"' \
  output/gnn-labs/fitting-data/data/synthetic-behavior.csv \
  > output/gnn-labs/demo.csv
uv run --locked step-by-step fit --data output/gnn-labs/demo.csv \
  --output output/gnn-labs/fixed-learning
uv run --locked step-by-step fit --data output/gnn-labs/demo.csv \
  --estimate-eta --output output/gnn-labs/fitted-learning
```

```sh
uv run --locked step-by-step compare \
  output/gnn-labs/fixed-learning output/gnn-labs/fitted-learning
```

Given two fit directories, `compare` lists each participant's estimates from both fits. It adds the log likelihood, the log evidence and the evidence difference when the two `history_sha256` fingerprints match, which shows that both fits scored the same choices. Add `--strict` to `fit` to make a fit that stops before converging an error. The two `fits.json` files hold the full results. `fitted_parameters` names the coordinates of `position`, `covariance` and `interval` in order, and `fixed_parameters` names the ones held at their prior value. The fitted results also include `history_sha256`, `position`, `covariance`, `estimates`, `interval`, `log_likelihood`, `log_evidence`, `converged`, `regularized`, `trajectory`, `inference_mode`, and `optimizer`. `estimates` uses natural units. `position` and `covariance` use the fitting coordinates, which are the logarithms of `alpha` and `rs` and the log odds of `eta` when it is estimated. `interval` lists the lower bounds and then the upper bounds in that parameter order. The [fitting chapter](#fitting) explains how to interpret them.

## G.3. Run the hand exercises and capstone {#software-hand-exercises .unnumbered}

For the [worked exercises](#worked-exercises), reproduce the exact static update, the companion-script convention, and both message-passing examples. The last command reproduces the [two-policy cost calculation](#pomdp).

```sh
uv run --locked gnn validate --strict models/appendix_static_exercise.md
uv run --locked step-by-step run --scenario appendix-static-exercise \
  --output output/paper-static
uv run --locked step-by-step run --scenario appendix-static-script \
  --output output/paper-static-script
uv run --locked step-by-step run --scenario appendix-hmm-example \
  --output output/paper-swap
uv run --locked step-by-step run --scenario appendix-hmm-exercise \
  --output output/paper-identity
uv run --locked step-by-step run --scenario policy-costs \
  --output output/policy-costs
```

Trace names follow their scenario IDs. For example, the static exercise writes `output/paper-static/traces/appendix-static-exercise.jsonl`.

### Reversal capstone {#software-capstone .unnumbered}

Copy the model and apply the concentration change from the [capstone](#synthesis) to `output/capstone-explore.md`.

```sh
mkdir -p output
cp models/explore_exploit.md output/capstone-explore.md
```

After editing, run the pair with the same seed.

```sh
uv run --locked gnn validate --strict output/capstone-explore.md
uv run --locked step-by-step run --scenario reversal --seed 20220204 \
  --output output/capstone-baseline
uv run --locked step-by-step run --scenario reversal --seed 20220204 \
  --model output/capstone-explore.md --output output/capstone-edited
uv run --locked step-by-step compare \
  output/capstone-baseline output/capstone-edited --field action_probabilities
```

### Door and warning-light model {#software-transfer .unnumbered}

For the [transfer exercise](#synthesis), save the new GNN model as `output/door.md` or substitute the path you chose in both commands. The scenario reads the prior from `D`, the likelihood from `A`, and the observed category from `ObservedOutcomes`, so keep those names. The run saves your file as `models/perception_figure3.md` and its compiled graph as `compiled-models/perception_figure3.json` in the output directory, and labels the two categories `state 1` and `state 2`.

```sh
uv run --locked gnn validate --strict output/door.md
uv run --locked step-by-step run --scenario perception-figure3 \
  --model output/door.md --output output/door-model
uv run --locked step-by-step lesson synthesis --output output/synthesis
uv run --locked step-by-step compare output/synthesis output/door-model
```

The last two commands run the module's baselines and list what your model changed relative to the binary model it started from.

## G.4. Fit observations and replay Figure 17 {#software-fitting .unnumbered}

### One-trial example {#software-fit-input .unnumbered}

Save the two recorded decisions from the [trial transcription](#fitting) as `output/one-trial.csv`.

```csv
participant,trial,decision,action,outcome
example,1,1,hint,left
example,1,2,left,win
```

```sh
uv run --locked step-by-step fit --data output/one-trial.csv \
  --output output/one-trial-fit
```

An action precedes its outcome on each row. Labels are lowercase. Use `left` or `right` for a hint outcome, `loss` or `win` after a machine choice, and `start,none` for a forced return following a direct choice. Number each participant’s trials from 1 and include one row for each decision 1 and 2.

### Generate and refit the teaching cohort {#software-refit .unnumbered}

```sh
uv run --locked step-by-step run --scenario fitting --output output/fit-demo
uv run --locked step-by-step fit \
  --data output/fit-demo/data/synthetic-behavior.csv \
  --output output/refit-two
uv run --locked step-by-step fit --estimate-eta \
  --data output/fit-demo/data/synthetic-behavior.csv \
  --output output/refit-three
```

For the source-matched individual fitting conventions add `--inference-mode spm-publication` and `--optimizer spm-newton` to the fit command.

### Reproduce Figure 17 {#software-figure17 .unnumbered}

Both archived seeds support `--bma-mode stable` (the default) and `--bma-mode literal`. Stabilized averaging computes weights from separate log determinants. Literal averaging uses the archived stock SPM relative evidence for the weights. Both run the fits and sample the reduced coefficient distributions in GNN. Each run writes `data/figure17-run.json` with the first-level and group results. Find the mode and weight source in `scenarios/figure17.json`. The [fitting chapter](#fitting) and [parity appendix](#numerical-parity) explain the comparisons.

```sh
uv run --locked step-by-step run --scenario figure17 --seed 20220204 \
  --output output/figure17
uv run --locked step-by-step run --scenario figure17 --seed 20220204 \
  --bma-mode literal --output output/figure17-literal-20220204
uv run --locked step-by-step run --scenario figure17 --seed 7 \
  --output output/figure17-seed7
uv run --locked step-by-step run --scenario figure17 --seed 7 \
  --bma-mode literal --output output/figure17-literal
```

The [reference execution notes](../numerical-parity.md) give the pinned author and SPM revisions, commands for the original numerical routines, and comparison commands for the archived witnesses. The [download index](#downloads) links to the native replay inputs, raw reference runs, and comparison reports.

## G.5. Build and package either manuscript edition {#software-render .unnumbered}

A scientific-only build runs the course and comparison assets without requiring the PDF toolchain.

```sh
uv run --locked pytest
uv run --locked step-by-step build --scientific-only --output output/science
```

The PDF and HTML editions use the pinned docxology/template renderer [@template]. Install matching Pandoc and pandoc-crossref binaries (tested with Pandoc 3.14 and pandoc-crossref 0.3.26), XeLaTeX, the TeX Gyre OpenType and math fonts, BibTeX, and Poppler. Use an absolute path for the separate renderer checkout.

```sh
export TEMPLATE_ROOT="/absolute/path/to/prepared/template"
git init "$TEMPLATE_ROOT"
git -C "$TEMPLATE_ROOT" fetch --depth 1 https://github.com/docxology/template.git \
  ea8d0d47339fdc59b9447a5331569fa91a90426b
git -C "$TEMPLATE_ROOT" checkout --detach FETCH_HEAD
uv sync --project "$TEMPLATE_ROOT" --locked --no-default-groups
uv run --locked step-by-step build --output output/tutorial
uv run --locked step-by-step build --bma-mode literal \
  --output output/literal-edition
```

Open `pdf/step-by-step-active-inference.pdf` for offline reading or `web/index.html` for linked navigation and MathJax equations. Use `artifacts.json` to check the source revision and file hashes, and `render.json` to check the PDF and HTML numbering. To include the raw reference files, pass `--spm-witnesses` with the extracted release’s witness directory to `build`. Each file must match the archived catalog hash.

```sh
uv run --locked step-by-step package --bundle output/tutorial \
  --output output/step-by-step-gnn.zip
```

The package command requires a rendered build and checks the archived file sizes and hashes. Hosted CI runs the default local gate; the release checks below are local because they need the archived witnesses and renderer tools. From a clean checkout, `scripts/local_ci.sh --witnesses DIR --render` runs lint, the test suite, both reference comparisons, two scientific builds compared file by file, and both rendered editions on the committed revision, then writes a receipt outside the checkout. It does not replay the lab commands above. Use a distinct archive name to package the literal edition. After a release is published, download its archive and compare the SHA-256 with the packaged file. The contributor guide, `docs/development/contributing.md` in the checkout, describes the release steps. [Verified releases](https://github.com/ActiveInferenceInstitute/Step_By_Step_Active_Inference/releases)
