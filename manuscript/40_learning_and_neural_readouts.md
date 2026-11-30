# 4. Learn across trials {#learning .unnumbered}

This chapter follows the paper's three steps. First update a distribution over a model parameter. Then ask how an uncertain likelihood can make a policy informative. Finally compare learning in stable and changing environments [@smith2022tutorial, pp. 31–36].

State inference and parameter learning operate on different timescales. Inference asks where the agent currently is. Learning asks how future trials should begin or how to predict their transitions and observations. A categorical distribution has a vector $\theta$ of nonnegative probabilities summing to one. Positive concentrations $a_i$ define a Dirichlet density over that simplex.

$$
p(\theta\mid a)=
\frac{\Gamma(\sum_i a_i)}{\prod_i\Gamma(a_i)}
\prod_i\theta_i^{a_i-1},
\qquad
\mathbb E[\theta_i\mid a]=\frac{a_i}{\sum_j a_j}.
$$ {#eq:dirichlet_density}

The mean in [@eq:dirichlet_density] gives the expected probabilities. At the same mean, a larger concentration sum gives a more concentrated density and a smaller change in the mean for the same new count. For example, $(1,1)$ and $(100,100)$ both have mean $(0.5,0.5)$. Adding one count to the first category moves that entry to $2/3$ in the first case and to $101/201$ in the second.

Expected counts can come from posterior states. For supported entries of an initial-state concentration $d$, use {{NOTATION_LEARNING_RATE}} for the weight of the current trial and {{NOTATION_RETENTION}} for the fraction of the previous concentration retained. Here $q(s_1)$ denotes the inferred categorical belief over the initial state after the trial. The publication-era update is

$$
d_{\mathrm{next}}=\omega d+\eta\,q(s_1).
$$ {#eq:concentration_update}

At $\omega=1$ in [@eq:concentration_update], the existing concentration is fully retained. With smaller $\omega$ previous evidence has less influence. Use the scenario's declared retention or forgetting parameterization when comparing versions of the companion scripts. The publication-era scripts were the reference for this guide. Later companion changes added a base-concentration floor and altered the direction associated with their named forgetting parameter.

For a likelihood column, a count adds the observed outcome weighted by the posterior responsibility of the conditioning state. A transition count uses a posterior over adjacent state pairs, or a declared approximation to it. Habit counts can use policy or action weights according to the generative model. Each count belongs to its stated random variable, and learning temporally static and time-indexed columns requires different indexing.

## Allocate an observed count to hidden causes {.unnumbered}

Take two possible causes and a two-outcome likelihood. One observation is outcome 1, and the posterior over causes is $(0.75,0.25)$. With unit learning rate and no forgetting, add $0.75$ to row 1 of cause 1 and $0.25$ to row 1 of cause 2. Row 2 receives zero. If both columns began at $(1,1)$, the updated means are $(7/11,4/11)$ and $(5/9,4/9)$. Normalize each column separately. Assigning a whole count to the most probable cause would throw away the uncertainty over which cause generated this observation. The explore–exploit examples learn the initial context through $d$, so the [learning traces](../traces/learning.jsonl) record its changing normalized prior [@smith2022tutorial, pp. 31–34].

## Compare information about states and parameters {.unnumbered}

A cue can tell you which machine is better in this trial. If the cue model itself is uncertain, a sample can also teach you how cues correspond to contexts on future trials. The first information gain reduces uncertainty about the current state. The second reduces uncertainty about a parameter such as $A$. Source Eqs. (38)–(40) subtract expected parameter information in the positive-cost convention for $G$. The same forecast probabilities can therefore have different $G$ under different likelihood concentration strengths [@smith2022tutorial, pp. 34–35].

In the paper's example, the [novelty model](../models/dirichlet_novelty.md) holds fixed the predicted outcome distribution. Compare the first two rows of its [trace](../traces/novelty.jsonl). The model's `Equations` block gives the calculation. For concentrations $a$ with column sums $a_0$, it forms $W=\tfrac12(1/a-1/a_0)$ entry by entry and scores a state belief $s$ by $(As)\cdot(Ws)$, where $A$ holds the column-normalized $a$. The approximate parameter information drops from $0.505$ to $0.0505$ when the starting count scale rises tenfold. Increasing the counts changes confidence in the likelihood with no change in its mean.

## Compare stable and reversed contexts {.unnumbered}

![Context learning over 30 trials with the left machine always better. The first row overlays realized choices on first-action probabilities. RS $=3$ begins with a hint on {{FIGURE10_RS3_HINTS}} trials and RS $=4$ begins with a hint on {{FIGURE10_RS4_HINTS}}. These counts come from the archived reference draws at the course seed, not from the article's own random stream. Outcomes appear below. Compare surprise, minimum expected free energy, peak precision, and the largest within-trial change in the normalized firing proxy. The final row gives the context belief before each trial. Reconstructed from [@smith2022tutorial, fig. 10, p. 36].](../figures/figure-10.png){#fig:figure_10 width=100% alt="Two reward preferences produce different hint rates while the left-better context stays fixed."}

[RS = 3 trial trace](../traces/learning-rs3.jsonl) · [RS = 4 trial trace](../traces/learning.jsonl)

![Reversal learning over 32 trials. At the dashed boundary, the better machine switches from left to right. Read the first-action probabilities and white-centered realized choices immediately before and after the switch, then follow the before-trial context belief at the bottom. RS $=3$ starts with a hint on {{FIGURE11_RS3_HINTS}} trials. RS $=4$ starts with a hint on {{FIGURE11_RS4_HINTS}}. These counts come from the archived reference draws at the course seed, not from the article's own random stream. Reconstructed from [@smith2022tutorial, fig. 11, p. 37].](../figures/figure-11.png){#fig:figure_11 width=100% alt="Across a left-to-right payoff reversal, choices and context beliefs change at different rates."}

[RS = 3 reversal trace](../traces/reversal-rs3.jsonl) · [RS = 4 reversal trace](../traces/reversal.jsonl)

The useful comparison is between action sequences, accumulated context evidence, and the uncertainty that remains. An agent can know where it usually succeeds and still observe a loss from that machine. A single reversal trace helps explain why this happens. Claims about average recovery times require multiple runs and a definition of recovery.

The source shows 30 trials in the stable-context example and 32 in reversal. Both compare win preference $RS=3$ against $RS=4$. Reversal changes the sampled context at trial five while the agent still infers context from evidence [@smith2022tutorial]. [Publication-era stable and reversal branches](https://github.com/rssmith33/Active-Inference-Tutorial-Scripts/blob/20a3c06456dec925a6b2f4bcdf3b1639ed5cfafb/Step_by_Step_AI_Guide.m#L660-L703)

## GNN lab 4. Separate a prior from its concentration {#gnn-lab-learning .unnumbered}

The [explore–exploit model](../models/explore_exploit.md) declares both `d_context` and `D_context`. The connection `d_context>D_context` records their relationship. The initial probability comes from dividing each concentration by the total concentration. The model also declares `eta: 0.5` and the retention setting `omega: 1` under `ModelParameters`.

1. Change only `d_context={(0.25, 0.25)}` to `d_context={(2.5, 2.5)}` in a copy of the model. What is the first prior now? How will the same first trial change the next prior?
2. Follow the [lab commands](#software-lab-learning) to use the same seed as the [baseline](../summaries/learning-rs3.csv). Compare the first trial's `concentration_left` and `concentration_right`, then the second trial's `p_left_prior`.

**Check.** Both starts are $(0.5,0.5)$. The hint makes the first-trial context posterior close to $(1,0)$, so the update adds about $0.5$ to the left concentration. The edited run ends the first trial at about $(3,2.5)$ and starts the second with $p(\mathrm{left})\approx0.5455$. The baseline changes to $(0.75,0.25)$ and $p(\mathrm{left})\approx0.75$. A larger initial concentration makes the same posterior evidence count for a smaller share of the updated total.
