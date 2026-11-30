# 5. Neural process theory {#neural-process .unnumbered}

A generative model specifies probabilities and dependencies. A process theory asks what operations could compute its inferences, and which measurements could distinguish implementations. Source Section 5, pp. 36–39, connects marginal message passing to one candidate circuit and uses the hint trial to show several observable consequences of its update rules [@smith2022tutorial].

## Follow the messages through a candidate circuit {.unnumbered}

Start at the observation in [@fig:figure_12]. One column represents each time $\tau$ in the inferred trajectory. When a new observation arrives at $t$, the solver can revise beliefs about the past, update the present estimate, and change its predictions. There is a separate set of state and error populations for each policy. The source circuit uses excitatory pathways to add sensory and adjacent-time contributions to a state prediction error. The current state's inhibitory contribution subtracts its existing log belief. The same-time subtraction and the forward and backward arrows implement the terms of [@eq:marginal_messages]. An update adds a scaled error to the logits $v$. Softmax turns those logits into normalized state activity.

![A candidate neural process for active inference. Match the labeled updates in A to the populations in B. Sensory input and messages from neighboring states contribute to state error, and the resulting state belief predicts outcomes. Policy prediction error changes precision, which returns to policy evaluation. The diagram illustrates a proposed computational routing [@smith2022tutorial, fig. 12, p. 38].](../figures/figure-12.png){#fig:figure_12 width=90% alt="Candidate neural routing connects state error to outcome prediction and policy error to precision."}

The top populations in the source circuit pool across policies. Each modulatory link weights a policy's state belief by that policy's posterior mass. For hidden factor $f$ and represented time $\tau$, the result is

$$
\bar{s}_{\tau,f}^{(t)}
=\sum_{\pi\in\mathcal P_t}q_t(\pi)\,s^{(t)}_{\pi,\tau,f},
$$ {#eq:state_model_average}

where $\mathcal P_t$ is the list of policies represented in the trace at observation time $t$. If a policy loses support after an action or new observation, its state estimate contributes less to the average. In the context factor of the hint task, the transition is the identity. The same hint can therefore make the left-better context probable at all three represented times.

## Connect a forecast to policy activity and learning {.unnumbered}

A policy-conditioned state belief predicts an outcome through $A$. The circuit in source Figure 12 connects that forecast to the expected-outcome error in Eq. (27) and adds the novelty term from Eqs. (38)–(40) when the likelihood is learnable. The simulation directly evaluates the expected free energy from risk and ambiguity, with parameter information where enabled. State prediction errors, by comparison, are explicit iterative corrections. These are two different computations to locate in the trace [@smith2022tutorial, pp. 22–24, 34–38].

In the proposed circuit, habitual weights $E$ favor their associated policies and high $G$ suppresses a policy. Precision $\gamma$ changes the strength of that suppression. Observed evidence enters separately through $F$ in [@eq:policy_posteriors]. The precision update can be interpreted as a dopamine-like modulation of policy evaluation. The level of $\gamma$ and its change per iteration correspond to the tonic and phasic proxies described in source Table 3. Action precision $\alpha$ acts later, after policy beliefs are pooled into action probabilities [@smith2022tutorial, pp. 30–31, 37–39].

At a slower timescale, matrix entries in $A$ or $B$ and vectors such as $D$ or $E$ can be interpreted as strengths of connections. A within-trial belief update changes activity. Repeated experience changes the concentrations that shape future activity and, for learned likelihoods, the information value of further observations. Source Section 5 also describes a proposed link between model reduction during rest and synaptic downscaling. There the question is which learned changes can be simplified while retaining explanatory power. That SPM extension is a separate model-reduction example [@smith2022tutorial, pp. 38–39].

## Read the activity and response panels {.unnumbered}

Return to panel C of [@fig:figure_08], which draws its context activity from the hint trial in panel A. During the first observation at $t=1$, the context heatmap shows uncertainty for all three represented times. At $t=2$ the hint provides evidence about all three represented times. At $t=3$ the win is consistent with the updated belief. This panel contains six firing proxies because each of the three represented epochs has two context states. Some traces overlap. The windows trace solver iterations rather than elapsed physiological time.

There are several ways to read the same activity. The firing curves show policy-averaged state probabilities. The raster illustrates spiking with independently seeded unit samples. The field-potential curves show within-epoch gradients of each activity channel. The spectral panel sums the magnitudes of all six channels' windowed transforms from 4 to 32 Hz on the solver's 64-sample-per-second model grid. All state probabilities at one represented epoch sum to one, so adding their signed changes would cancel. A field-potential or ERP proxy needs a defined channel selection, projection, or transform. The precision panel shows the signed source proxy $8\nabla_i\gamma_i+\gamma_i/8$. The [auditory chapter](#auditory) specifies the projection for its synchronized cross-level waveforms. The [parity appendix](#numerical-parity) compares these readouts with the SPM numerical output.

## Locate a GNN connection in the trace {.unnumbered}

In the [explore–exploit GNN model](../models/explore_exploit.md), find `B_context` in `StateSpaceBlock` and its identity matrix in `InitialParameterization`. The line `s_context-B_context` in `Connections` identifies the transition dependency. The hint likelihood instead connects `s_context` and `s_behavior` to the observed `o_hint` through `A_hint`. These edges describe what depends on what. The solver supplies the message schedule.

Open the [initial observation record](../initial-inference/explore-averse.jsonl) and the [hint trial trace](../traces/explore-averse.jsonl). In the record for observation epoch 2, fix the context factor and the first represented epoch. Multiply each policy's `state_policy_beliefs.context` vector for that epoch by the matching `policy_posterior` weight. Sum to check `state_beliefs.context` using [@eq:state_model_average]. Repeat for the other two represented epochs. An identity transition and a diagnostic hint explain the common rise in left-context belief.

To isolate one message update, use the [prediction-error example](../traces/prediction-error.jsonl). The normalized-transpose row has forward message $(0.55,0.45)$ and backward message approximately $(0.4667,0.5333)$. Applying softmax to its recorded logits gives a first-state probability of approximately $0.6741$. The published article prints $0.6886$ for this example [@smith2022tutorial, p. 23]. Its displayed {{NOTATION_REVERSE_TRANSITION}}, with columns $(0.475,0.525)$ and $(0.525,0.475)$, differs from the column-normalized transpose of the transition matrix it states, whose columns are $(0.4,0.6)$ and about $(0.533,0.467)$. The trace uses the stated matrix. Finally compare the [novelty traces](../traces/novelty.jsonl). Scaling concentration while keeping the categorical mean fixed changes the expected value of learning without changing that likelihood prediction.
