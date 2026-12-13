# 1. Beliefs, evidence, and free energy {#foundations .unnumbered}

Use this chapter to work from a visible cue to a belief about a hidden state, then ask which action could produce a useful next observation. It follows the paper's Sections 1.1–1.3 [@smith2022tutorial, pp. 3–10]. This module also runs the [rain example](#formal-reference) from Appendix A, whose [arithmetic trace](../traces/appendix-rain.jsonl) shows the sum and product rules that the chapter relies on.

```{=latex}
\Needspace{8\baselineskip}
```

## One observation can favor multiple explanations {.unnumbered}

Let {{NOTATION_STATE}} be a hidden cause and {{NOTATION_OUTCOME}} a realized observation. The generative model specifies a prior $p(s)$ and a likelihood $p(o\mid s)$. Multiply each prior entry by the likelihood for the observed outcome, then divide all entries by their sum:

$$
p(s\mid o)=\frac{p(o\mid s)p(s)}{\sum_{s'}p(o\mid s')p(s')}.
$$ {#eq:bayes_update}

The denominator in [@eq:bayes_update] is the evidence $p(o)$. It is the probability that the model assigned to the observation before seeing it. The update is defined when that probability is positive. In a categorical model, one outcome can support two explanations with different weights. The belief update shifts probability among the explanations and preserves total probability, as shown in [@fig:figure_01].

![Bayesian inference from a shaded disc. A shows the cue. In B, outlined pale bars give the priors, hatched bars give the likelihoods, and red bars give the posteriors. The concave hypothesis accounts for $0.45\times0.90=0.405$ of the total cue evidence $0.46$. Normalizing gives $P(\mathrm{concave}\mid o)\approx0.88$. Reconstructed from [@smith2022tutorial, fig. 1, p. 4].](../figures/figure-01.png){#fig:figure_01 width=90% alt="Shaded disc and bars showing how the cue raises the concave belief to 0.88."}

[Exact perception trace](../traces/perception.jsonl)

::: {.definition #def:process_model title="Generative process and model"}
The **generative process** produces outcomes. The **generative model** specifies hypotheses about that process and their probability. In the perception–action loop the agent conditions on acquired observations and chooses actions that can change its future observations.
:::

The process and model play different roles in [@fig:figure_02], as defined in [@def:process_model]. A direction to look may help distinguish otherwise plausible explanations.

![One iteration of the perception–action cycle. Follow $o_t$ from the world to the model and $a_t$ back. The generative process produces the observation and determines how action changes the world. The generative model assigns beliefs to its hidden causes and evaluates policies before action. Adapted from [@smith2022tutorial, fig. 2, p. 5].](../figures/figure-02.png){#fig:figure_02 width=90% alt="The world sends an observation to the model, and the model sends an action back."}

Reconstruct the minimum in [@fig:opening_beliefs] with the [static inference trace](../summaries/perception-figure5.csv). Multiply each prior probability by the likelihood for that state. Their sum gives the probability of the observation. How far above the minimum is the free energy if the agent retains its prior? Compute the divergence in the direction from that prior to the posterior, then compare the result with panel B.

## Approximate inference and the two forms of $F$ {.unnumbered}

Surprisal is $-\log p(o)$. It is measured in nats when the logarithm is natural. An observation with probability $1$ has zero surprisal, and an observation with probability $0.1$ has about $2.30$ nats. This quantity describes the evidence assigned by the model. Psychological surprise would need a separate theory and measurement. For the shaded-disc observation, the evidence $0.46$ corresponds to about $0.777$ nats.

It is useful to score a candidate belief distribution $q(s)$. Define its variational free energy by $F[q]=\mathbb E_q[\log q(s)-\log p(o,s)]$. For any observation of positive evidence, substituting $p(o,s)=p(s\mid o)p(o)$ gives

$$
F[q]=D_{\mathrm{KL}}(q(s)\,\|\,p(s\mid o))-\log p(o).
$$ {#eq:free_energy_bound}

::: {.proposition #prop:free_energy_minimum title="Exact posterior minimizes variational free energy"}
For a fixed observation, the evidence term in [@eq:free_energy_bound] is constant in $q$. The remaining KL divergence is nonnegative and vanishes at the exact posterior. The variational minimum therefore occurs there whenever the posterior belongs to the admissible family.
:::

The minimum in [@fig:figure_03] illustrates [@prop:free_energy_minimum]. A second expansion substitutes $p(o,s)=p(o\mid s)p(s)$:

$$
F[q]=D_{\mathrm{KL}}(q(s)\,\|\,p(s))-\mathbb E_q[\log p(o\mid s)].
$$ {#eq:complexity_accuracy}

In [@eq:complexity_accuracy] the first term is complexity, the change from the prior measured in nats. The second subtracts accuracy, the expected log likelihood. Computing both expansions on a small example gives a direct test of the implementation.

![Exact and variational solutions for the same observation. A divides the joint masses $0.40$ and $0.10$ by their sum. B evaluates $F$ for candidate beliefs $q(s_1)$. The guide lines meet at the exact posterior $0.80$ and the evidence bound $-\ln(0.50)\approx0.693$ nats. The red point at $0.90$ shows the cost increase after passing the minimum in this example. Reproduced from [@smith2022tutorial, fig. 3, p. 5].](../figures/figure-03.png){#fig:figure_03 width=90% alt="The exact posterior and the minimum of the free-energy curve both occur at state probability 0.80."}

[Binary model inputs and exact posterior](../traces/perception-figure3.jsonl)

To check the normalization by hand, subtract the largest log weight from every entry before exponentiating. The constant cancels in the ratio. The same stable softmax is used for beliefs over policies and, after action marginalization, for action selection. Terms with zero weight contribute zero to expectations. Placing positive posterior mass on a state forbidden by the model incurs infinite divergence unless the model explicitly replaces structural zeros with a declared numerical floor.

## Expected free energy of a future observation {.unnumbered}

Suppose you can either look for another cue or make a choice now. In a partially observable Markov decision process, the current state summarizes the history needed to predict the next state, once the next action is specified. The agent receives outcomes and carries a distribution over that state. A policy specifies a sequence of allowed controls. Knowing the state would simplify the forecast; deciding under uncertainty requires averaging over the state's possible values [@smith2022tutorial, pp. 5–10].

A state prior $D$ predicts where the agent starts. Outcome preferences $C$ encode which observations the agent would favor, including their times. For example, an initially equal belief about which machine pays better is compatible with a strong preference to observe a win. A simulated environment still needs its own likelihood and transition probabilities.

At a future time $\tau$, a policy predicts a joint distribution $q(o_\tau,s_\tau\mid\pi)$. Here the predictive joint combines the model likelihood with the forecasted state belief. Write {{NOTATION_PREFERENCE_PROBABILITY}} for the normalized outcome preferences at that time. This gives the risk-plus-ambiguity cost for one epoch [@smith2022tutorial, Eq. (13)].

$$
G_{\pi,\tau}=
D_{\mathrm{KL}}\!\left(q(o_\tau\mid\pi)\,\middle\|\,
                       {{SYMBOL_PREFERENCE_PROBABILITY}}(o_\tau)\right)
 +\mathbb E_{q(s_\tau\mid\pi)}\!\left[H\!\left(p(o_\tau\mid s_\tau)\right)\right].
$$ {#eq:risk_ambiguity}

For a fixed policy and epoch, outcome entropy minus expected likelihood entropy is the mutual information $I_q(s_\tau;o_\tau)$. Expanding [@eq:risk_ambiguity] gives $G_{\pi,\tau}=-\mathbb E_{q(o_\tau\mid\pi)}[\log {{SYMBOL_PREFERENCE_PROBABILITY}}(o_\tau)]-I_q(s_\tau;o_\tau)$. A policy can lower its cost by producing preferred outcomes or by predicting informative ones. The policy score sums the epoch costs over the scoring horizon. When the likelihood is learnable, expected information about its parameters contributes a distinct novelty term, also subtracted from the cost [@smith2022tutorial, Eqs. (38)–(40); @dacosta2020synthesis].

**Predict first.** Two actions have identical expected preference cost. One yields a cue whose color is reliably tied to the hidden state. The other yields a color from the same marginal distribution independently of the state. Which has lower $G$? The reliable cue has larger mutual information and therefore lower $G$. Looking at the frequency of colors alone misses this difference.

## GNN lab 1. Condition on a different observation {#gnn-lab-perception .unnumbered}

Open the [shaded-disc GNN model](../models/perception.md) alongside the [original run](../traces/perception.jsonl). In `StateSpaceBlock`, `A[2,2,type=float]` declares two outcome rows and two hidden-state columns. `Connections` links the prior to the state, the state to the likelihood, and the likelihood to the observation. `InitialParameterization` supplies the values for this calculation. The order of hypotheses is concave, convex.

1. Find `A` and `D` in the model. The [extracted model](../compiled-models/perception.json) lists the same arrays as `A_matrix` and `D_vector`. Each parenthesized tuple in a GNN array is one row, so concave is the first column of `A`. Which two entries should sum to 1 for a fixed concave state?
2. In a copy of the model, change `ObservedOutcomes={(0)}` to `ObservedOutcomes={(1)}`. GNN array indices in these examples start at zero. Predict the new evidence and concave posterior before using the [lab commands](#software-lab-perception).

**Check.** The concave column sums $0.9+0.1$. The edited observation selects the second row of $A$. The joint weights are $0.1(0.45)=0.045$ and $0.9(0.55)=0.495$, giving evidence $0.54$ and concave posterior $1/12\approx0.0833$. Compare those values with the edited model's summary.
