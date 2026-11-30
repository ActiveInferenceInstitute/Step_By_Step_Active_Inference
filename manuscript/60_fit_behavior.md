# 7. Fit and compare behavioral models {#fitting .unnumbered}

Forward simulation asks what actions a model predicts when its parameters are supplied. Model inversion asks which parameters make observed actions probable. A behavioral record in this resource has columns for participant, trial, decision, action and outcome. The example data are simulated so the generating parameter values are available for a recovery comparison.

![Accepted fit iterations, action-precision recovery, and protected exceedance from the Figure 17 workflow](../figures/abstract-fitting.png){width=98%} \
*A follows accepted variational Newton iterations for one participant. Compare the fitted and generating action precision in B. The dotted diagonal marks exact recovery. In C, protected exceedance is near one-half for each model. The comparison aligns the two simulated cohorts by generating-grid position [@smith2022tutorial, fig. 17, pp. 48–52].*

## Transcribe an observed trial {.unnumbered}

The paper's trial record has three observation times and two intervening actions. Its example starts at the initial screen, takes the hint, observes a left cue, chooses the left machine, and then wins. The context factor has a single structural control. The choice factor changes after each action and identifies the choice modality. The start observation, repeated context control, and choice modality are implicit in the companion's encoding. The two recorded action–outcome pairs are hint–left and left–win [@smith2022tutorial, pp. 48–49].

Interpret the first `left` as an outcome following `hint`, and the second `left` as an action following that outcome. For a participant who chooses a machine first, the second row is `start,none`. It records the forced continuation of that path. Read the admissible action sequences in the [explore–exploit GNN](../models/explore_exploit.md) and predict which second actions are possible after `hint` versus after a direct machine choice. In `V`, a hint can be followed by left or right, and a machine choice only by the return to start. The observed win belongs after the machine action, so it can inform later choices and trial learning [@smith2022tutorial, pp. 49–51].

Consider how much two free decisions can tell you about parameters even when the optimizer converges. The [fitting instructions](#software-fit-input) give the runnable record.

## Likelihood, priors, and posterior checks {.unnumbered}

For a candidate parameter vector $\theta$, replay each participant's observations in chronological order. At decision $j$, let $y_{<j}$ contain the observations and actions available before that decision, including the current pre-choice observation. Score the recorded action $a_j$ first, then incorporate its outcome into the history for the next decision. The introductory fit uses a reduced exact-context replay kernel. Its sequential action log likelihood for $J$ decisions is

$$
\mathcal{L}(\theta)=\sum_{j=1}^{J}\log p_\theta(a_j\mid y_{<j}).
$$ {#eq:behavior_likelihood}

In [@eq:behavior_likelihood], each term scores a choice with the probability calculated from its own pre-choice history. The source-matched fitter adds machine epsilon to that probability before taking its logarithm. Larger action precision and a stronger preference for early reward can both make an already favored direct choice more probable. This tradeoff can make fitted parameters correlated even when a model predicts actions well. Inspect the joint posterior covariance as well as marginal intervals. A concentrated posterior can reflect a strong prior or informative observed actions.

The worked example optimizes a Gaussian-prior log joint in transformed coordinates. Positive parameters such as $\alpha$ and RS use logs, and the learning rate $\eta$ uses a logit. The prior locations for those coordinates are $\log 16$, $\log 5$, and $0$. The diagonal prior variances are $0.25$. Around the optimum $\hat\theta$, a local Laplace approximation uses the positive curvature matrix of the negative log joint, $K$, for covariance $K^{-1}$. The approximate log evidence is the log joint at the optimum, including the prior's normalizer, plus $\tfrac{n}{2}\log(2\pi)-\tfrac12\log|K|$, where $n$ is the number of free coordinates. The exported optimization trajectory uses the unnormalized log joint because its omitted constant has no effect on the fitted mode.

Maximum likelihood maximizes the action log likelihood in [@eq:behavior_likelihood]. Maximum a posteriori estimation adds the log prior over candidate parameter values. Model evidence averages the likelihood over that prior, which is why a model can gain accuracy at the mode while losing evidence. The introductory fitting lab uses a posterior mode and its local curvature. The Figure 17 replication uses the source variational Laplace updates, evidence, and Gaussian posterior [@smith2022tutorial, pp. 47, 49–51].

There are two kinds of prior here. The agent's categorical context prior and payoff preferences are part of the agent's task model. The experimenter's estimation priors express uncertainty about parameters like action precision. A variance of $0.25$ on $\log\alpha$ constrains values relative to the estimation center on that scale. It does not set the agent's belief about which machine is better. In the GNN, find `FitPriorNatural` and `fit_prior_variance`, then distinguish them from the generative truth and the context counts [@smith2022tutorial, pp. 49–51].

![GNN reconstruction at seed {{FIGURE17_SEED}}, following the source fitting and recovery example [@smith2022tutorial, fig. 17, p. 48]. A connects accepted Newton steps from prior to fit. Crosses mark rejected proposals in A and B and generating values in C and D. E shows posterior covariance on the transformed scale. Read the vertical distance from the diagonal in F–H as recovery error. Below, compare full PEB coefficients with the model-averaged means from {{FIGURE17_BMA_DRAWS}} {{FIGURE17_BMA_LABEL}} draws. The panels use different vertical scales and show $\pm1.96$ marginal standard deviations.](../figures/figure-17.png){#fig:figure_17 width=100% alt="Newton trajectories, fitted-versus-generating parameters, and uncertainty for full and averaged group effects."}

[Figure 17 trajectories and predictions](../traces/figure17.jsonl) · [Native recovery and group estimates](../data/figure17-run.json) · [Matched Octave comparison](../spm-figure17.json)

Start with the dotted diagonal in the recovery panels. A point above it means the fit overestimated the parameter. In the group row, compare a circle and diamond at the same parameter within one panel. The center shows the estimate, and the interval shows uncertainty around it. Models that fix a coefficient at zero can move the averaged estimate toward zero.

The single-participant example uses a 32-trial reversal with a switch after trial four and generating values $\alpha=4$, $\mathrm{RS}=6$. Each recovery cohort crosses $\alpha\in\{4,16,24\}$ with $\mathrm{RS}\in\{4,6\}$. The two-parameter cohort fixes $\eta=0.5$. In the three-parameter cohort the generating values are $0.2$ for the first three participants and $0.8$ for the last three. The source's post-fit probability check in that cohort uses the generating learning rate and fitted action precision and win preference. Variational inversion fits all three parameters. [Publication-era fitting driver](https://github.com/rssmith33/Active-Inference-Tutorial-Scripts/blob/20a3c06456dec925a6b2f4bcdf3b1639ed5cfafb/Step_by_Step_AI_Guide.m#L705-L1145)

The [Figure 17 run instructions](#software-figure17) cover both archived seeds.

## Interpret an individual fit {#refit-the-history-and-inspect-the-outputs .unnumbered}

Simulation produces histories with known generating parameters. Inversion estimates parameters given observed histories, using the same task GNN in the demonstration. The [refitting commands](#software-refit) reproduce both steps.

The fitted `position` and `covariance` describe the approximate posterior on the transformed scale (the counterparts of the paper's `DCM.Ep` and `DCM.Cp`). The reported `estimates` and `interval` are back-transformed for interpretation. Approximate `log_evidence` corresponds to the paper's `DCM.F`, and `log_likelihood` scores actions at the fit. Use the convergence and regularization indicators alongside the optimization trajectory. To diagnose parameter dependence, divide each off-diagonal covariance by the product of its two marginal standard deviations to get a posterior correlation. Examine that correlation alongside the estimates and widths [@smith2022tutorial, pp. 50–51].

**Check the model's predictions.** In the [fitting trace](../traces/fitting.jsonl) choose `kind == "prediction"`, `participant == "demo"`, and `model == 2`. Find the average of `observed_action_probability` on all rows and again on just decisions where the participant had a choice. Treat `decision == 2` with `action == 0` as the forced continuation. The seeded example gives about $0.881$ across 64 rows and $0.788$ across the 36 actual choices. Forced rows contribute probability one, which can make the overall average look better. The `fitted_simulation` rows give fresh choices from the fitted parameters under the same task schedule. Compare hint frequency or the rate of choosing the recently better machine across the reversal, then explain what each check can establish [@smith2022tutorial, pp. 51–52].

## Recovery, model comparison, and groups {.unnumbered}

**Parameter recovery.** Simulate across the plausible parameter region, fit every history, and compare estimated and generating values. Plot dispersion, systematic bias, and plausible intervals. A strong correlation in a six-participant demonstration can coexist with biased estimates or poor coverage.

**Model comparison.** The publication-era driver constructs separate two- and three-parameter generating cohorts and places their evidences side by side in the random-effects comparison. The Figure 17 replay preserves those columns in source order. To ask which model predicts a given participant's observed actions better, fit both candidates to the same history. The introductory fitting example demonstrates that paired design. [Two-parameter cohort](https://github.com/rssmith33/Active-Inference-Tutorial-Scripts/blob/20a3c06456dec925a6b2f4bcdf3b1639ed5cfafb/Step_by_Step_AI_Guide.m#L894-L926) · [Three-parameter cohort](https://github.com/rssmith33/Active-Inference-Tutorial-Scripts/blob/20a3c06456dec925a6b2f4bcdf3b1639ed5cfafb/Step_by_Step_AI_Guide.m#L1025-L1060) · [Source model-evidence call](https://github.com/rssmith33/Active-Inference-Tutorial-Scripts/blob/20a3c06456dec925a6b2f4bcdf3b1639ed5cfafb/Step_by_Step_AI_Guide.m#L1178-L1188)

**Group modeling.** Carry each participant's uncertainty to the next level. The teaching example uses a Gaussian likelihood approximation with an intercept, group indicator, synthetic age and shared random-effect variance. It removes the first-level prior contribution before group analysis. Compare full and reduced designs to see which coefficients are supported by the simulated histories. The six synthetic participants illustrate the method and support no substantive empirical conclusion.

## Decide what the recovery and group results support {.unnumbered}

In the [paired teaching summary](../summaries/fitting.csv), the `recoverability` rows compare estimates against known values. Read correlation and root-mean-square error together. In the teaching cohort the learning-rate correlation is about $0.957$, yet its root-mean-square error is about $0.206$ on the unit interval. A high correlation can show ordering even when point estimates remain imprecise. Compare those diagnostics with the two seeded Figure 17 runs before interpreting differences between participants [@smith2022tutorial, pp. 50–52].

The `random_effects_model_comparison` rows answer a different question. One row per participant enters the comparison, with one log evidence per candidate model. Expected frequency is the mean population share for a model. Ordinary exceedance is the posterior probability that a model has the largest population share, conditional on allowing those shares to differ. Protected exceedance also allocates probability to the null hypothesis of equal frequencies. With two models and Bayesian omnibus risk $r_0$, the posterior probability of that null, it combines ordinary exceedance $\mathrm{XP}_k$ with the null probability $1/2$ [@rigoux2014bms].

$$
\mathrm{PXP}_k=(1-r_0)\,\mathrm{XP}_k + \frac{r_0}{2}.
$$ {#eq:protected_exceedance}

**Check.** In the paired teaching cohort, the three-parameter model's ordinary exceedance is about $0.989$ and $r_0$ is about $0.625$. Substitution in [@eq:protected_exceedance] gives a protected exceedance of about $0.68$. Then open the Figure 17 results and identify which participant history contributes to each evidence column [@smith2022tutorial, pp. 51–52].

For the parametric empirical Bayes example, inspect the `group_design` rows and the `group_effects` row. The design includes an intercept and centered group and synthetic age. Each column of the reported coefficient matrices corresponds to one transformed parameter, and each row to a regressor. The intercept measures an offset from the estimation prior center. Locate the group-by-learning-rate cell and compare its interval and inclusion in `full` and `reduced`. The reduced result fixes excluded coefficients to zero. Its `relative_log_evidence` compares the reduced design to the full design. A selected synthetic age coefficient in this six-person simulation is a reminder to validate a group workflow over more histories before interpreting a design effect [@smith2022tutorial, p. 52].

## Follow the source group reduction and averaging {.unnumbered}

The source passes the six three-parameter first-level posteriors to PEB. Let $g_i$ be the group code ($+1$ for the first three participants and $-1$ for the next three). The age placeholder is generated from a standard normal draw $\xi_i$ as $30+5\xi_i$. A bar denotes the average over all six participants. Centering the covariates gives the design

$$
X_{i,:} = \left(1,\;g_i-\bar g,\;5(\xi_i-\bar\xi)\right).
$$ {#eq:figure17_group_design}

In [@eq:figure17_group_design], the difference between the two group codes is two units. At equal age, the fitted difference between groups on a transformed parameter scale is twice its group coefficient. The age regressor is simulated independently and illustrates group-model uncertainty in a small sample. The [group GNN](../models/figure17_group.md) defines the contrast, age distribution, and sample count. The explore–exploit GNN supplies the first-level likelihood, transition, preference, and learning tensors, along with the parameter values and priors used in the replay. [Source PEB design](https://github.com/rssmith33/Active-Inference-Tutorial-Scripts/blob/20a3c06456dec925a6b2f4bcdf3b1639ed5cfafb/Step_by_Step_AI_Guide.m#L1374-L1409)

The companion script calls `spm_dcm_peb_bmc` on the full group posterior. Its automatic search scores nested models by fixing selected group coefficients to zero. For a small set of eligible coefficients it scores every inclusion mask. For a larger set it first screens single-coefficient removals by evidence, evaluates a smaller joint space, and repeats if the winning model removes coefficients. In the final search space, posterior model probabilities weight the evidence for including each coefficient [@smith2021companion].

The highest scoring mask describes one candidate model. Stochastic Bayesian model averaging propagates uncertainty over masks. SPM uses an evidence window and samples a model $m$ at each iteration. It then samples the group coefficient vector $\boldsymbol{b}$ from that model's reduced Gaussian posterior.

$$
m_i \sim \operatorname{Categorical}(\mathbf{w}),\qquad
\boldsymbol{b}_i \mid m_i \sim
  \mathcal{N}\!\left(\boldsymbol{\mu}_{m_i},\boldsymbol{\Sigma}_{m_i}\right).
$$ {#eq:group_bayesian_model_average}

In [@eq:group_bayesian_model_average], $\mathbf{w}$ is the normalized evidence weight of the models in the averaging window, and the Gaussian moments belong to each reduced model. The source reports the sample mean and sample variance of each coefficient. These estimates can change with the seed even when the model probabilities stay fixed. The [parity appendix](#numerical-parity) compares both steps with the pinned source using matched posteriors, priors, and draws.

Consider the cumulative probabilities as cut points on the unit interval. A uniform draw selects the model whose interval contains it. The stabilized GNN mode calculates the evidence weights without forming an ill-conditioned matrix product. The literal SPM mode uses the weights from the archived Octave calculation. Both modes fit the participants and estimate the reduced Gaussian models in GNN. At seed 7, two draws fall between the slightly different cut points. This makes model selection sensitive to rounding even when the retained set of models agrees.

**Check.** In the [comparison report](../spm-parity.json), find the exhaustive and greedy searches. Identify a mask that drops a group coefficient and check that the winning mask agrees across seeds. Then compare the model-averaged coefficients within each seed. Relate the group analysis to the first-level `DCM.Ep` and `DCM.Cp` counterparts in [GNN lab 6](#gnn-lab-fitting).

## GNN lab 6. Fit two hypotheses to the same choices {#gnn-lab-fitting .unnumbered}

Find `FitTruth`, `FitPriorNatural`, and `fit_prior_variance` in the [explore–exploit GNN](../models/explore_exploit.md) or its [native extraction](../compiled-models/explore_exploit.json). `FitTruth` supplies the values that generate the demonstration participant. `FitPriorNatural` records the parameter prior centers in natural units before transformation. Here $\alpha$ sharpens the action distribution, $\mathrm{RS}$ scales the win log preference, and $\eta$ weights context learning.

1. Predict what happens to the number of fitted coordinates when you let the learning rate vary. Use the [lab commands](#software-lab-fitting) to fit both hypotheses to the demonstration participant's choices. In both fits the same GNN and the same observations define the task.
2. Compare `log_likelihood`, `log_evidence`, `covariance` and `estimates` across the fits. Which model assigns a larger likelihood at the fitted point? Which has the greater approximate evidence once uncertainty and the prior are integrated?

**Check.** The fixed-rate fit has two free coordinates and holds $\eta=0.5$. The free-rate fit has three coordinates and estimates $\eta$ near $0.54$. On the default demonstration history the log likelihood at the fitted mode is about $-13.75$ with a fixed rate and $-13.65$ with the rate fitted. The approximate log evidences are about $-17.29$ and $-17.34$, respectively. The ordering changes, and the evidence difference is small. Simulating choices from known parameters and estimating parameters given fixed choices answer different questions.
