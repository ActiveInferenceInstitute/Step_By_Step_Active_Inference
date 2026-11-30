# Numerical parity with the publication-era SPM code

The reference runs execute the publication-era companion solver and SPM12 r7771 helpers in GNU Octave 8.4.0 on Linux ARM64 with LAPACK 3.12.0. The article's driver shuffles its random seed. The archived runs use controlled seeds 20220204 and 7 and record the variates consumed. Verification covers these Octave runs, including two independently replayed Figure 17 averaging modes. [Paper](https://doi.org/10.1016/j.jmp.2021.102632) · [Pinned authors' companion scripts](https://github.com/rssmith33/Active-Inference-Tutorial-Scripts/tree/20a3c06456dec925a6b2f4bcdf3b1639ed5cfafb) · [Pinned SPM12 helpers](https://github.com/spm/spm12/tree/3085dac00ac804adb190a7e82c6ef11866c8af02)

## Check the archived witnesses

Extract the verified bundle from the release and run the comparators from the corresponding source checkout. Set `witnesses` to the extracted `spm-witnesses/` directory. These checks use the archived numerical files and the locked Python environment. [Releases](https://github.com/ActiveInferenceInstitute/Step_By_Step_Active_Inference/releases)

```sh
witnesses="/absolute/path/to/step-by-step-gnn/spm-witnesses"
uv run --locked python scripts/compare_spm_reference.py "$witnesses" \
  --report output/spm-parity-recheck.json --tapes output/spm-uniforms-recheck.json
uv run --locked python scripts/compare_spm_figure17_reference.py \
  --seed-files "$witnesses/figure17-20220204-demo.mat" \
    "$witnesses/figure17-20220204-cohorts.mat" "$witnesses/figure17-20220204-group.mat" \
  --seed-files "$witnesses/figure17-7-demo.mat" \
    "$witnesses/figure17-7-cohorts.mat" "$witnesses/figure17-7-group.mat" \
  --inputs output/spm-figure17-inputs-recheck.json \
  --report output/spm-figure17-recheck.json
```

Use the `passed` field for the aggregate result and the individual metrics for tested quantities, tolerances, and maximum errors. `spm-parity.json` records the dynamics, fitting, and Gaussian group fixtures. `spm-uniforms.json` records the dynamics draw tapes. `spm-figure17.json` covers the end-to-end seeded Figure 17 workflows, and `spm-figure17-inputs.json` holds their source-derived inputs. Find these four files in `catalog/` in the checkout and at the root of the extracted bundle. Keep the original `spm-witnesses/` bytes for `build --spm-witnesses`, which checks the archive hashes.

## Generate the SPM fixtures

Use the pinned source revisions. Keep the pristine upstream files outside this checkout. Check the SHA-256 of the author files the runners use. The first five are executed whole. The supplement runner evaluates fixed line ranges of the last six, so a changed file would shift what it runs.

| Source file | SHA-256 |
|:--|:--|
| `Step_by_Step_AI_Guide.m` | `93386202918ba7aa8559fd9f60495967ffcafc3562a1aa824588f490fcf1a790` |
| `Step_by_Step_Hierarchical_Model.m` | `f0bf4c1f00de5d5a46fd4a0585c19cef3e73d18a60cd1e045fee9badaf4fe06d` |
| `spm_MDP_VB_X_tutorial.m` | `ba77aa61593c7cab8afc4f5fdfadb94a40a0c037efbda8c73eb7abe59693958a` |
| `spm_MDP_VB_ERP_tutorial.m` | `3131dc996e4497ca94759bab6596da9d78d38933d3d0796a011683caa635b3f9` |
| `Estimate_parameters.m` | `6840e19d0c5459819a13bbd16a0207afc06e09413be109fe88ec7516dca28408` |
| `VFE_calculation_example.m` | `5f3f43e9df91b9c524bedb72d21556b04f28966811553e580fa00a53500e8608` |
| `EFE_learning_novelty_term.m` | `50a686c25de342e5785da0e5d7f9a1b35b1d08854a483f55c998025986a4f261` |
| `EFE_Precision_Updating.m` | `7c92a37ec07e4dea3bd2704367ba050bd0eebbd9ec0e0e0178308c498ef4c1cc` |
| `Prediction_error_example.m` | `297e4331b15a9530ec77f690f7e382bb2bc2b4e076606cd5f4de09b8806f8f64` |
| `Pencil_and_paper_exercise_solutions.m` | `2e61c5228cf036555218515da57d5756f1465317e839202e56365128509ec899` |
| `Message_passing_example.m` | `584d3ebcce9beda0c29268c3fa5028d8e59a8cd378c922a4c7015610822af469` |

The automatic group audit records the five SPM source hashes below. The runner uses a temporary copy to suppress graphics and record search decisions, posterior inputs, and random draws. It keeps the requested prior, evidence calculation, and sampling calls intact.

| Group source file | SHA-256 |
|:--|:--|
| `spm_dcm_peb_bmc.m` | `550a2a4ef48b7c765098158a220fbada22640fe6a62475d1ed5655c574e85fbd` |
| `spm_dcm_bmr_all.m` | `48d7a1998f66617dde9cd1944707485439bd9abc01abb9e7c5192a0695a9537a` |
| `spm_dcm_bma.m` | `bdc3d99cf4888d7c2770efe1a0aa36f4af5727164aabffd8379380e870d8ed14` |
| `spm_multrnd.m` | `3edecf62fd72e542bfa256365933d1fa5aa764309a144157c7db4b561b23b1bc` |
| `spm_normrnd.m` | `5304b876bb66a5373ac4ea11354a0f74af5bba290878454777f7474a350ec47b` |

From the checkout, run the following in Octave, replacing the author, SPM, and output paths with absolute paths. Use a fresh output directory to preserve the archived files. The Octave wrapper inserts explicit column separators and parentheses in the flat constructor's binary-complement expressions while preserving the formulas. The SPM solver and neural routines use their pristine files. The optimizer wrapper enables `M.nograph` to run the original estimator headlessly.

```matlab
author = '/path/to/author';
spm_root = '/path/to/spm12';
out = '/path/to/witnesses';
addpath(fullfile(pwd, 'scripts'));
run_spm_reference(author, spm_root, out, 'all');
run_supplement_reference(author, spm_root, fullfile(out, 'supplement.mat'));
run_spm_optimizer_reference(author, spm_root, fullfile(out, 'flat.mat'), ...
    fullfile(out, 'fitting.mat'), out);
run_spm_bms_reference(spm_root, fullfile(out, 'bms.mat'));
run_spm_peb_reference(spm_root, fullfile(out, 'peb.mat'));
run_spm_group_reference(spm_root, fullfile(out, 'group.mat'));
alternate = fullfile(out, 'seed-7');
run_spm_reference(author, spm_root, alternate, 'flat', 7);
run_spm_reference(author, spm_root, alternate, 'auditory', 7);
copyfile(fullfile(alternate, 'flat.mat'), fullfile(out, 'alternate-flat.mat'));
copyfile(fullfile(alternate, 'auditory.mat'), fullfile(out, 'alternate-auditory.mat'));
```

Point the first comparator in [Check the archived witnesses](#check-the-archived-witnesses) at the new output directory to compare those results. The baseline dynamics scenarios use the captured uniforms at seed 20220204 when the scenario and sampling schedule match, including supported model edits. Other dynamics seeds use NumPy uniforms. The group fixture witnesses carry separate uniform and Gaussian tapes for seeds 20220204 and 7.

## What passed

- **Explore–exploit and learning.** The two forced Figure 8 histories and both preference settings for each Figure 10 and 11 task cover 126 trials. Against the same draws, actions, outcomes, states, and draw counts agree exactly. The checked tensor, probability, free-energy, iteration, count, and neural proxy values agree within an absolute tolerance of 1e-10. The comparison reverses SPM's negative-free-energy score convention when reading the positive GNN costs. Native results follow the SPM convergence rule, the joint predictive information gain, the policy window, and the concentration weights even for structural zeros.
- **Auditory hierarchy.** The two published conditions and the all-high control cover 30 trials and the selected epoch-4 ERP windows. The literal source fields determine the main comparison. Native results carry lower likelihood and prior counts between epochs and trials and preserve the upper policy window. State, tone, feedback, and report indices and the number of draws agree exactly. Compared fields span both levels and the signed ERP sample arrays for trial 1 and trial 10. The paper-intended softened-weights and linked-prior variants remain available as alternative profiles.
- **Fitting likelihood.** Four fixed parameter vectors are scored against the same eight observed trials. The original callback supplies the outcomes and scores the recorded actions after running SPM. A second reference conditions on the recorded actions as well. Both produced the same scores here, even when SPM sampled a different action. With fixed outcome history and fixed policies, the sampled process actions do not change the policy likelihood. The native GNN reproduces both forms, including the outcomes-only sampled actions under the shared draws.
- **Individual inversion and model selection.** The native SPM Newton profile matches the posterior centers, covariance matrices, and variational log evidence from the authors' estimator in the two- and three-parameter checks on those eight trials. Use `fit --inference-mode spm-publication --optimizer spm-newton` for this profile. The two-model random-effects comparison also matches SPM on the same six-person matrix of log evidences, including expected frequencies, exceedance, protected exceedance, and Bayesian omnibus risk.
- **Group empirical Bayes and explicit reductions.** The native `fit_spm_peb` compares one full-rank six-subject design with matched transformed posterior means, covariance matrices, and common priors. The source uses an intercept, group and centered age, with a separate log precision for each of three parameters. The native fit agrees on the full coefficients, covariance, log precisions and evidence. `reduce_spm_peb` also agrees for five fixed inclusion masks, including dropping age, dropping group, and removing one intercept. Under Octave the runner supplies an adapter for SPM’s temporary-file deletion, leaving the calculations intact.
- **Automatic group reduction.** The authors pass the full PEB model to `spm_dcm_peb_bmc` with no explicit model list. The automatic path delegates to `spm_dcm_bmr_all`. Its evidence function for screening and enumerating masks and its posterior reduction function for averaging use different numerical floors. The native search tests the coefficient order, single-removal screening, joint masks, evidence, posterior and inclusion probabilities, and the evidence window. It uses the chosen mask as the base when rebuilding the candidate posteriors for averaging, preserving the original order even when several candidates then share a mask. [Authors’ group analysis](https://github.com/rssmith33/Active-Inference-Tutorial-Scripts/blob/20a3c06456dec925a6b2f4bcdf3b1639ed5cfafb/Step_by_Step_AI_Guide.m#L1406-L1411) · [SPM group comparison](https://github.com/spm/spm12/blob/3085dac00ac804adb190a7e82c6ef11866c8af02/spm_dcm_peb_bmc.m) · [Automatic search](https://github.com/spm/spm12/blob/3085dac00ac804adb190a7e82c6ef11866c8af02/spm_dcm_bmr_all.m)
- **Stochastic Bayesian model averaging.** At seeds 20220204 and 7 the comparison replays the uniform model draws and the successive Gaussian innovations as consumed by Octave. It checks every model choice, draw count and sampled coefficient, then compares the mean and sample variance returned by the authors’ group-analysis entry point. We align recorded Gaussian coordinates with the native eigenvectors before applying the native eigenvalues. This handles eigenvector signs and arbitrary rotations within repeated eigenspaces. The source seed labels identify each Octave run, and ordinary native seeding uses NumPy’s own generator. [SPM model averaging](https://github.com/spm/spm12/blob/3085dac00ac804adb190a7e82c6ef11866c8af02/spm_dcm_bma.m) · [SPM Gaussian draw](https://github.com/spm/spm12/blob/3085dac00ac804adb190a7e82c6ef11866c8af02/spm_normrnd.m)
- **Independent seed check.** Seed 7 repeats all 156 dynamics trials, including the conditioned cases, with separately captured draws. The native standalone scenario commands use seed 20220204 as the archived course baseline.
- **Deterministic companion exercises.** The checks cover variational free energy, the precision recurrence, parameter novelty, state prediction errors, risk and ambiguity, and the static, dynamic, and sequential message-passing exercises. The exact hand-calculation answer remains in the manuscript alongside the script's $0.01$ log offset. Select `appendix-static-script` to reproduce the script or `message-passing-script` to examine its two observation schedules.

## Regenerate the Figure 17 witnesses

The reference runs the original Sim = 4 inversion and the separate Sim = 5 recovery cohorts. The code selects the original driver sections, makes four matrix expressions unambiguous in Octave, disables graphics, and records the solver’s inputs, random draws, and Newton iterates. It uses the original 32-trial reversal and the original parameter grid. Each root seed controls the demo, the twelve individual case streams, and a group stream. Participant $i$ in the $p$-parameter cohort starts at `root_seed + 1000*p + i`. The group stream starts at `root_seed + 4000`. This layout permits parallel cases while keeping generation, fitting, and post-fit replay in source order within each case.

The `participant` branch also accepts a trailing `'memoized'` option. It reuses the original likelihood only at bitwise-identical transformed coordinates for the same observed history. Each cached call advances the same uniform stream. The archived cases record when the adapter was used. The validation compared literal and cached scores, finite-difference gradients and Hessians, and complete RNG states. A full 32-trial rerun of seed 7’s first three-parameter case also matched generation, every Newton iteration, posterior covariance, evidence, and post-fit replay bit for bit. That run reused 84 evaluations and computed 140 with the original likelihood.

With the same Octave source paths and a fresh `out` folder, run the following. Each participant writes to its own directory. The final copies give each witness a distinct filename, so one comparison can bind both seeds.

```matlab
for seed = [20220204 7]
    case_root = fullfile(out, sprintf('%d', seed));
    demo_path = fullfile(case_root, 'demo');
    run_spm_figure17_reference(author, spm_root, demo_path, seed, 'demo');
    for p = [2 3]
        for i = 1:6
            case_path = fullfile(case_root, sprintf('gen%d-%02d', p, i));
            run_spm_figure17_reference(author, spm_root, case_path, seed, 'participant', p, i);
        end
    end
    cohort_path = fullfile(case_root, 'cohorts');
    run_spm_figure17_reference(author, spm_root, cohort_path, seed, 'controlled-cohorts', case_root);
    group_file = fullfile(case_root, 'figure17-group.mat');
    run_spm_group_reference(spm_root, group_file, ...
        fullfile(cohort_path, 'figure17-cohorts.mat'));
    copyfile(fullfile(demo_path, 'figure17-demo.mat'), ...
        fullfile(out, sprintf('figure17-%d-demo.mat', seed)));
    copyfile(fullfile(cohort_path, 'figure17-cohorts.mat'), ...
        fullfile(out, sprintf('figure17-%d-cohorts.mat', seed)));
    copyfile(group_file, fullfile(out, sprintf('figure17-%d-group.mat', seed)));
end
```

Point the Figure 17 comparator at these six files in demo, cohorts, group order for each seed. A fresh MAT file can have a new creation header. Keep its newly generated comparison and input archive together.

The group stage was rerun in the same pinned Octave container using each archived cohort. Both group files were byte-identical to the archived witnesses after the 116-byte MAT-file descriptive header containing the creation time.

The native comparison starts from the GNN task specification and captured innovations. It independently generates the histories, runs variational Newton, scores the fitted behavior, and computes recovery and the six-by-two evidence matrix. The native group fit uses those independently recovered posteriors and the GNN group specification with the captured age innovations. The report includes search candidates, sampling probabilities, and the reduced and averaged results. A standard manuscript build renders the 20220204 run with stabilized averaging.

## Figure 17 averaging modes

Dropping coefficients can make the precision product inside SPM’s log determinant severely ill-conditioned. In `stable` mode the implementation evaluates the four log determinants separately. Its reference uses the same factorization on the stock Octave inputs. In `literal` mode the implementation weights the retained models with archived stock relative evidence in the stock candidate order. Both modes compute model choices from the matched uniforms and their own weights. Generation, inversion, PEB, automatic search, reduced posteriors, and coefficient sampling run natively in both modes. The separate controlled Gaussian fixture suite uses the literal determinant calculation.

Use `run --scenario figure17 --seed 7 --bma-mode literal` to inspect the stock choices in a native scenario run, or keep the default `stable` mode to examine the factorized result. The equivalent options are available at seed 20220204. The scenario JSON records the selected mode and its evidence source.

The two seeds generated 832 trials and 26 individual fits. Generated histories, post-fit replay indices, and Newton acceptance decisions agreed exactly. At both seeds, native literal mode agrees with stock SPM on all 1,000 selections, and stabilized mode agrees with the independently reconstructed factorized replay. At seed 20220204 the modes select identical candidates. At seed 7 they differ at two draws because the same uniforms fell between the literal and factorized boundaries. The table uses one-based numbering. In `data/figure17-run.json`, read offsets 83 and 758 of `group.averaged.model_indices` and add one to each stored candidate index.

| Draw at seed 7 | Matched uniform | Literal SPM candidate | Stabilized GNN candidate |
| ---: | ---: | ---: | ---: |
| 84 | 0.38521521096759004 | 8 | 9 |
| 759 | 0.35822118545554726 | 5 | 6 |

The comparison report `spm-figure17.json` includes the exact boundaries, per-mode probabilities, and coefficient errors. Its paired checks reuse the same independently generated histories, fits, and reduced posteriors for both modes. The largest absolute coefficient-draw residual was approximately 1.19e-7 across the two seeds in either mode.

The BMR score grid is also sensitive to small differences in the fitted covariance. At seed 7 the largest end-to-end raw log-evidence difference was 5.65e-6. The 12 entries above the original 3e-6 benchmark were low-weight candidates with source scores below −261. Providing the exact stock PEB posterior to the native reduction made the raw-grid residual smaller than 1e-8. The end-to-end comparison checks the native PEB coefficients and covariance, the selected masks and model probabilities, and the factorized evidence of retained models.

The paper’s group code consumes only the six three-parameter participants. Its random-effects model comparison aligns the two separate cohorts by position on the generating grid. Its three-parameter post-fit check uses the generating learning rate, while the inversion fits it. The dedicated report preserves these source choices. [Author simulation, inversion, and replay](https://github.com/rssmith33/Active-Inference-Tutorial-Scripts/blob/20a3c06456dec925a6b2f4bcdf3b1639ed5cfafb/Step_by_Step_AI_Guide.m#L705-L1188) · [Author group analysis](https://github.com/rssmith33/Active-Inference-Tutorial-Scripts/blob/20a3c06456dec925a6b2f4bcdf3b1639ed5cfafb/Step_by_Step_AI_Guide.m#L1344-L1411)

## Native group reduction and residual bounds

For a native run on participant posteriors, use `fit_spm_peb` with the first-level means, covariances, common priors, and the intercept-first design. Pass that result to `search_spm_bmr` in `step_by_step.spm_group_search`. The search returns a history of the candidate masks, evidence, and selected models. `average_spm_models(search["averaging_models"], seed=7)` in `step_by_step.spm_group_average` draws from the reduced posteriors. Its means and variances use effect-by-parameter coordinates, corresponding to the transpose of the source PEB layout. The report's `automatic_group` sections record the winning masks, posterior inclusion probabilities, averaging weights check, and sampled counts for both reference seeds.

| Group fixture | Candidate masks by search round | Averaged models | Maximum sampling-weight error | Maximum aligned draw error |
|:--|--:|--:|--:|--:|
| Six coefficients, fitted from eight subjects | 64 | 16 | 2.98e-9 | 8.48e-14 |
| Twelve coefficients, supplied full group posterior | 256, 256 | 4 | 1.79e-13 | 3.17e-13 |
| Nine coefficients, tutorial design fitted from six subjects | 256, 8 | 2 | 5.59e-11 | 1.91e-13 |

The twelve-coefficient fixture prunes three terms on the first pass and reranks the nine remaining terms. The nine-coefficient fixture reuses the individual posteriors from the fixed-reduction test. All 6,000 sampled model indices and the numbers of Gaussian coordinates agree exactly. Across the three cases the largest search-score difference is 1.01e-10, the largest reduced-evidence difference passed to BMA is 1.01e-7, and the Monte Carlo means and variances differ by at most 9.03e-15 and 3.58e-15. The largest evidence residual occurs when the structural-zero floor produces an ill-conditioned determinant product. The native path uses a direct matrix inverse factorization to follow SPM's computation. Verification covers the authors’ automatic branch and these Gaussian fixtures.

Exact discrete checks use zero tolerance. Flat numerical checks use absolute tolerance 1e-10. For the upper auditory run, most checks use 1e-8. The shared concentration terms can put a common offset of order 1e8 on upper expected free-energy scores. The comparator checks raw scores with an absolute term of 1e-6 and a relative term of 1e-13, and separately checks the actual contrast between active policies at 1e-6 absolute. The precision, prediction error and dopamine-like projection have their own fixed limits in the report. These are bounds on specific outputs of this controlled rerun.

Figure 17 uses newly generated seeded histories with the publication-era model, recovery grid, and group workflow. The Figure 8 raster illustrates modeled activity under its documented seed. Wall-clock processing times depend on the runtime.
