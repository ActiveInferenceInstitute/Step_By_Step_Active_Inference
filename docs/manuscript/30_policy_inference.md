```{=latex}
\Needspace{8\baselineskip}
```

# 3. Build and run the explore–exploit task {#explore-exploit .unnumbered}

Translate the choices and observations into a generative model, then use a complete trial to trace the inference from available evidence to action.

Return to the opening comparison in [@fig:opening_behavior]. Compare the first controls in A. At RS $=4$, the agent is almost certain to ask for a hint. At RS $=8$, it divides its belief between playing left and right. B shows how agreement between new evidence and the prospective score raises precision. C follows the before-trial belief that left is better after the marked switch [@smith2022tutorial, figs. 8, 9, and 11].

## Build a trial as a model {.unnumbered}

Start with a paper sketch of three epochs. At the first epoch the agent observes its start location. Between epochs it chooses a control. At the second epoch it can see a hint, a reward, or the consequences of staying. At the third epoch it can receive its delayed reward or return to start. The better machine remains fixed within each trial. Source Table 1 and Figure 4 define the state labels, controls, and five legal paths [@smith2022tutorial, pp. 24–26].

Work through three checks in the [task GNN](../models/explore_exploit.md) and its [compiled model](../compiled-models/explore_exploit.json).

1. **Represent the task.** List the two context states and the four locations on paper. In `StateSpaceBlock` locate both factors and all three observation modalities. Pick the context in which left is better and the location at left. The win and loss entries in the corresponding likelihood column should be $0.8$ and $0.2$. Explain which column describes the hint instead.
2. **Represent possible actions.** Read one column of `V` or one slice of `V_controls` as a trial path. These policy columns encode how many choices may be considered and when they are legal. The transition for context passes on its previous state. The transition for location implements the chosen control. Predict the last location of a direct-left versus a hint-then-left policy.
3. **Keep conditions comparable.** `D_process` controls the simulated better machine. `D_context` and `d_context` represent the agent's prior and counts. Trace which are fixed within one replay and which can change through learning between trials. Relate the times of the direct and hinted wins to their corresponding columns of `C_reward`.

**Check.** In `A_hint` the second behavior column is the hint location, and there the left cue has probability 1 in the left-better context. In `V`, counting columns from 1, column 4 is direct left, `(2,0)`, and ends back at the start location. Column 2 is hint then left, `(1,2)`, and ends at the left machine. Within one replay `D_process` and the agent's `D_context` are fixed, and only the counts in `d_context` change between trials. In the win row of `C_reward`, a direct win is scored in the second time column, worth 4, and a hinted win in the third, worth 2.

Inspect the compiled parameters and a trace from either reported path alongside the manuscript before changing the baseline in the lab. The [module commands](#software-setup) also reproduce the isolated five-policy precision calculation.

## From predicted outcomes to a sampled action {.unnumbered}

**Which free energy?** Variational free energy evaluates a proposed state belief against observations already available. With an exact posterior its excess over surprisal vanishes. Expected free energy ranks policies under predictions of outcomes still to come. A perfect fit to the past does not fix the ranking of future choices. Two policies can give the same probability to every observation so far and still predict different outcomes under the same preferences.

Generalised free energy treats future outcomes as latent variables. In the discrete factorisation of Parr and Friston [@parr2019, eqs. 19–20], a future contribution contains a divergence from a candidate state belief to its policy prediction, plus outcome risk and expected likelihood entropy under that candidate. Setting the candidate equal to the prediction removes the state divergence. The full objective also includes observed terms and a divergence over policies. The update below uses separate observed and prospective costs. Adding them does not in general evaluate that joint functional.

For each policy obtain $F_\pi$ from observations so far and $G_\pi$ from forecasted consequences. With {{NOTATION_POLICY_PRECISION}} positive, the first distribution scores policies using habit and prospective cost. The second includes the observed-data score at the current update.

$$
\pi_0=\operatorname{softmax}(\log E-\gamma G),\qquad
\pi=\operatorname{softmax}(\log E-F-\gamma G).
$$ {#eq:policy_posteriors}

In [@eq:policy_posteriors], {{NOTATION_EXPECTED_COST}} is a cost. The pinned SPM solver stores negative free energies as scores in its output fields, while this guide's traces record positive costs. Reverse the sign before comparing the two. A policy becomes unlikely if its forecast is unattractive, if its past actions contradict what occurred, or if it has very little baseline probability.

Write $q_t(\pi)$ for the policy posterior used at the decision and $u^\pi_t$ for the control prescribed by $\pi$ at that decision. First sum over policies that prescribe the same immediate action. Then apply {{NOTATION_ACTION_PRECISION}} to those pooled masses [@smith2022tutorial, Eq. (28)].

$$
m_t(u)=\sum_{\pi:\,u^\pi_t=u}q_t(\pi),\qquad
p_{\alpha,t}(u)=\frac{m_t(u)^\alpha}{\sum_{u'}m_t(u')^\alpha}.
$$ {#eq:action_marginal_precision}

In [@eq:action_marginal_precision], $\alpha>0$ and zero mass remains zero. At $\alpha=1$ the marginal is unchanged. Increasing $\alpha$ concentrates probability on the largest masses. The expected-free-energy precision $\gamma$ acts earlier on policy scores. Source Table 3 describes this step in words that can be read as a second softmax over action probabilities. The companion follows source Eq. (28), $\sigma(\alpha\log m_t)$, which is the same power form [@smith2022tutorial, Eq. (28) and Table 3]. The task model sets `alpha: 32` under `ModelParameters`. At that value a modest lead in policy mass becomes a near-certain action, so read `policy_before_choice` to see how a change moved the policies and `action_probabilities` to see what the agent would do.

When reading a trial record, check the time indices. The recorded observation time $t$ marks information available to the agent. The state index $\tau$ marks the point in the trajectory under inference. A posterior $s_{\pi,\tau}$ at $t=3$ can revise a belief about $\tau=1$. The choice probability at one decision is determined by the observations available then.

The factorized marginal-message calculation keeps separate categorical marginals for context and location, indexed by policy and represented epoch. Forward, backward, and likelihood contributions update those marginals as in [@eq:marginal_messages]. After the update, the posterior across policies provides the weights for the displayed state mixture. The JSON Lines trace also preserves the component state marginals, message iterations, realized modalities, and the risk, ambiguity, and novelty components of prospective scoring.

![Two conditioned explore–exploit histories in the left-better context. A asks for the hint and wins left at RS $=4$. B plays right, loses, and returns to start at RS $=8$. The state panels show beliefs about represented epochs $\tau$ after the final observation. The $t$ labels locate observation updates within the policy and neural traces. Darker shade means larger probability, preference, or normalized activity. Gray in the legal-path grid identifies controls. Rings mark realized states, actions, or outcomes. Compare precision after the hint in A with its drop after the loss in B. In C, line color distinguishes left- and right-better hypotheses and line pattern distinguishes their represented epochs. The raster is a seeded illustration. Reconstructed from [@smith2022tutorial, fig. 8, p. 29].](../figures/figure-08.png){#fig:figure_08 width=100% alt="Hint and direct-choice trials show different policy and precision trajectories beside simulated neural readouts."}

[Hint then left](../traces/explore-averse.jsonl) · [Direct right then loss](../traces/explore-seeking.jsonl)

The scenario names `explore-averse` and `explore-seeking` describe the attitude to risk set by the win preference, not whether the agent explores. The risk-averse agent asks for the hint first. The risk-seeking agent plays a machine directly.

[Initial update, hint case](../initial-inference/explore-averse.jsonl) · [Initial update, direct case](../initial-inference/explore-seeking.jsonl)

The cue-then-left path lets the reader see how a hint makes posterior mass concentrate on policies compatible with that hint and action. The direct-right path illustrates an early commitment under an outcome preference that favors a faster choice. The recorded choices and outcomes specify the paths for comparison. Predictive action probabilities are still computed before consuming the stated choice. This distinction helps diagnose weak model support for a demonstrated action.

**Read a record in the paper's order.** In the first record with an observed hint, read the cue in `observations`, compare `state_policy_beliefs` across compatible policies, and inspect their paired `variational_free_energy` and `expected_free_energy`. Follow `policy_before_choice` into `action_probabilities` before looking at the recorded action. In the next record, check the realized reward. Use the direct-loss path to explain why an unattractive realization and an initially attractive forecast can occur in the same trial. Source Tables 2 and 3 connect the analogous solver arrays to update steps and interpretation [@smith2022tutorial, pp. 27–31].

Darker cells represent higher probabilities in the belief panels. Markers locate the realized states, actions, and observations. The policy-sequence heatmap encodes action indices. The firing panels in [@fig:figure_08] use conditional state activity from the message-passing update sequence. Local changes and their time-frequency summary use model-time units. The unit raster is a separate seeded illustration.

## Update precision from a change in policy beliefs {.unnumbered}

Set $\beta=1/\gamma$. In the shape–rate convention used in source Table 2, an expected-free-energy precision with shape-one Gamma distribution and rate $\beta$ has mean $1/\beta$. For a fixed initial rate $\beta_0$ and step denominator $\psi\geq 1$, define $G_{\mathrm{error}}=(\pi-\pi_0)^\top(-G)$. The rate update is

$$
\beta_{\mathrm{new}}=\beta-(\beta-\beta_0+G_{\mathrm{error}})/\psi.
$$ {#eq:precision_update}

If new evidence favors policies that $G$ had scored well, the difference vector points toward $-G$. At $\beta=\beta_0$, this gives positive $G_{\mathrm{error}}$. Equation [@eq:precision_update] then lowers $\beta$ and raises $\gamma$. The teaching recurrence keeps $\beta$ at or above $10^{-4}$ so an edited model cannot produce a negative rate. The publication-matched profile applies the update without that floor. When evidence favors previously unattractive choices, the opposite can happen. Follow the signs in [@fig:figure_09] and recompute both policy distributions after updating the weight.

![Opposite responses of expected-free-energy precision. The top row shows the normalized directions of $\pi-\pi_0$ and $-G$. With positive initial projection in A, precision rises from $1$ to about $1.16$ after one update and settles near $1.28$. With negative initial projection in B, it falls to about $0.20$ and settles near $0.14$. Compare the middle row's levels and the bottom row's changes using the shared vertical scales. Reproduced from [@smith2022tutorial, fig. 9, p. 32].](../figures/figure-09.png){#fig:figure_09 width=90% alt="Policy precision rises when new evidence supports well-scored policies and falls when it opposes them."}

[Both precision update sequences](../traces/precision.jsonl)

The angle is most informative when both vectors are nonzero. A plot can rescale them for readability. The dot product that drives inference uses the unscaled values. Source Figure 9 prints two equal habit weights $E=(0.5,0.5)$, $F=(20,1)$, and $G=(10,9)$ on the left or $G=(1,9)$ on the right. With $\beta_0=1$ and $\psi=2$, the first precision values are about $1.1554$ and $0.2001$, respectively [@smith2022tutorial]. The [two-policy inputs](../models/policy_precision.md) preserve these cases.

Source Section 3.2, pp. 29 and 31, separately computes a five-policy precision update for the hint trial [@smith2022tutorial]. The initial policy probabilities are approximately $(0.0417,0.8332,0.0418,0.0417,0.0417)$, so most of the mass already sits on policy 2, hint then left. The policy posterior puts about $0.9523$ on policy 2. Applying [@eq:precision_update] gives $G_{\mathrm{error}}\approx0.3567$, $\beta\approx0.8216$, and $\gamma\approx1.2171$. The pinned precision script starts with this five-policy vector. Compare the [fixed numerical input trace](../traces/policy-precision-hint.jsonl) with the full hint history. [Publication-era precision script inputs and recurrence](https://github.com/rssmith33/Active-Inference-Tutorial-Scripts/blob/20a3c06456dec925a6b2f4bcdf3b1639ed5cfafb/EFE_Precision_Updating.m#L18-L58)

## GNN lab 3. Follow a policy from model to action {#gnn-lab-policies .unnumbered}

Open the [explore–exploit GNN](../models/explore_exploit.md). Compare the axis order in four declarations. `A_reward` uses (outcome, context, behavior), `B_behavior` uses (next state, previous state, control), `V` uses (decision, policy), and `V_controls` appends the state-factor axis to `V`. In `V`, behavior codes 0–3 mean start, hint, left and right. The context control is always 0.

1. Read column 3 of `V`, counting columns from 1. Which path does it encode? In `B_behavior`, which rows hold the probability mass for the hint control?
2. Copy the model and replace `E={(0.2, 0.2, 0.2, 0.2, 0.2)}` with `E={(0.05, 0.45, 0.45, 0.025, 0.025)}`. Which policies gain prior mass? Predict which entries of `policy_before_choice` change at the first decision when the action and outcome history is held fixed.

**Check.** Column 3 is `(1,3)`, so the path is hint then right. `B_behavior` places probability 1 in the hint-state row for every previous state under control 1. Policies 2 and 3 both begin with hint. Use the [lab commands](#software-lab-policies) and compare the first records of the edited and [baseline traces](../traces/explore-averse.jsonl). The five `expected_free_energy` values stay fixed. The second and third entries of `policy_before_choice`, policies 2 and 3 counting from 1, sum to about $0.4025$ in the baseline and $0.9179$ after the edit. `action_probabilities` applies action precision after this aggregation, and with `alpha: 32` it already gives the hint a probability near 1 in both runs. The replay fixes the logged hint action. Read the effect of the new prior in `policy_before_choice`.
