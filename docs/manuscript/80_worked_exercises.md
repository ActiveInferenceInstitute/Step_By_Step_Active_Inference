# Appendix B. Worked exercises {#worked-exercises .unnumbered}

Work the [static](#exercise-static) and [two-time](#exercise-two-times) examples on paper first. The third exercise checks how policy probabilities become action probabilities. For each exercise, predict a result, locate its inputs in the model, and identify the matching record in the bundle. The first two follow the printed examples and exercises in source Appendix B [@smith2022tutorial, pp. 57–59]. The module also reruns the [rain example](#formal-reference) of source Appendix A, so its [trace](../traces/appendix-rain.jsonl) sits beside the exercise traces. [Appendix G](#software-hand-exercises) gives the commands. The [source concordance](#source-fidelity) identifies the comparable publication-era scripts [@smith2021companion].

## B.1. Invert a static generative model {#exercise-static .unnumbered}

The [static example model](../models/appendix_static_example.md) and its [trace](../traces/appendix-static-example.jsonl) hold this calculation. Set $D=(0.5,0.5)$. The first outcome has probabilities $(0.9,0.3)$ under the two states. After seeing it, the unnormalized weights are $(0.45,0.15)$, so the evidence is $0.6$ and the posterior is $(0.75,0.25)$.

**Exercise.** Use $D=(0.75,0.25)$ and first-outcome likelihoods $(0.8,0.2)$. Predict the evidence and which state is favored, then compute the exact posterior.

**Solution.** The joint weights are $(0.60,0.05)$, yielding evidence $0.65$. The posterior is $(12/13,1/13)$. In log space the same update is $\operatorname{softmax}(\log(0.60),\log(0.05))$. The posterior odds are $12$, the product of prior odds $3$ and likelihood ratio $4$.

**Check the native GNN.** In the [static exercise file](../models/appendix_static_exercise.md), find the prior `D`, the observation-by-state likelihood `A`, and the recorded observation. The paper's first observation corresponds to GNN index 0 and selects the first row of `A`. Which cells determine the two weights $0.60$ and $0.05$? Compare your predicted posterior for state 1 with the first record in the [packaged trace](../traces/appendix-static-exercise.jsonl). The trace numbers states starting at 1. Each row gives one state's likelihood, prior, and posterior, and repeats the common evidence [@smith2022tutorial, pp. 57–58].

The [companion-script trace](../traces/appendix-static-script.jsonl) adds $0.01$ inside the prior and likelihood logarithms. Its first-state probability is $0.9185318$. The [exercise commands](#software-hand-exercises) reproduce both conventions.

## B.2. Pass messages through two times {#exercise-two-times .unnumbered}

The dynamic example uses $D=(0.75,0.25)$, first-outcome likelihoods $(0.8,0.2)$, and a transition that swaps the two states. The first outcome occurs at the first time and the complementary outcome at the second. Initialize both approximate marginals uniformly. Apply the first-time and last-time equations from [the model chapter](#pomdp) in order, treating yet-unobserved likelihoods as flat. Add $0.01$ inside each log in this arithmetic example. After the first observation, the first entry is about $0.8683$ for the first time and $0.2865$ for the second. After the second observation, it is about $0.9115$ and $0.0781$, respectively. The second observation reinforces retrospectively the view that the first hidden state was the first category.

**Exercise.** Change $D$ to $(0.5,0.5)$, use the identity transition, and let the two observations both be the first outcome with likelihoods $(0.9,0.1)$. Start from uniform marginals. Apply the same log offset and sequential update order as in the preceding example. Record the first-state belief at the four pairs $(t,\tau)=(1,1),(1,2),(2,1),(2,2)$. Compare the two values at $t=2$ with the exact posterior.

**Solution.** On the first sweep the prior and reverse messages are constant for the first state. Normalizing $(0.91,0.11)$ gives its first entry $0.8922$. The unobserved second time uses only the half-weighted forward log message and yields $0.7345$. Repeating with the second observation available gives about $0.9315$ and $0.9663$. The identity transition means the exact posterior uses two independent emissions from the same class. Using the original exact likelihoods, the first-state probability is $0.9^2/(0.9^2+0.1^2)=81/82$ at both times. The difference highlights effects of the approximate update, numerical floor and finite sweep count.

**Read the messages.** In the published worked example, the prior contributes $(\tfrac12\log .76,\tfrac12\log .26)$ to the first update, and the observation contributes $(\log .81,\log .21)$. The backwards message from the uniform future belief is constant across states. Adding the entries and applying softmax gives $(.8683,.1317)$. When updating the second time at $t=1$, the observation has yet to arrive. Its two equal log entries cancel in the softmax, leaving the swapped first-time belief as the sole informative input. The half-weighted transition message makes the second-time distribution less extreme [@smith2022tutorial, p. 58].

Locate the transition and observations in the [swap model](../models/appendix_hmm_example.md) and the [identity exercise model](../models/message_passing.md). The latter's `B` preserves the state, whereas the former's `B` swaps it. Ask which entries change in [@eq:marginal_messages] when you move from $(t,\tau)=(1,2)$ to $(2,1)$. In the trace, `log_past` and `log_future` already include the half weights. Add them to `log_observation` and apply softmax to reproduce the one-sweep result. The summary also gives the exact filtered and smoothed probabilities [@smith2022tutorial, p. 58].

The [swap trace](../traces/appendix-hmm-example.jsonl) and [identity trace](../traces/appendix-hmm-exercise.jsonl) expose the update sequence. At $(2,1)$ in the swap example, the nonconstant backward message is about $(-.1619,-.6078)$. The second observation enters the likelihood at $(2,2)$. In this one-sweep schedule, the $(2,1)$ update uses the earlier prediction at $(1,2)$. To check the approximation gap, compare `single_sweep` and `smoothed` at each epoch in the [identity summary](../summaries/appendix-hmm-exercise.csv).

## B.3. Interrogate a policy trace {#exercise-policy-trace .unnumbered}

**Exercise.** Suppose three policies have posterior weights $(0.45,0.35,0.20)$. The first two prescribe the same cue action and the third prescribes a direct action. Compute action probabilities at $\alpha=1$ and $2$.

**Solution.** The policy masses aggregate to $(0.80,0.20)$. At $\alpha=1$ those are the action probabilities. At $\alpha=2$ use weights $(0.64,0.04)$, which normalize to $(16/17,1/17)$ by [@eq:action_marginal_precision]. Squaring before pooling would give a cue probability of $65/73$. Compare these two numbers to see why the order of operations matters.

**Exercise.** Imagine changing the payoff preference for winning at a late time while holding the current state estimates fixed. Predict which quantities can change on the next policy scoring step and which require a new observation.

**Solution.** The preference contribution to $G$ changes as soon as policies are rescored. The forecast conditional on one fixed policy stays the same during this scoring step. Policy weights and the action distribution can change immediately. A new observation supplies evidence for a within-policy state update, and a completed trial can update concentration parameters when learning is enabled. In the [hint-first trace](../traces/explore-averse.jsonl), locate `expected_free_energy` and `policy_before_choice` on the first decision row. Then identify the observed outcome and the resulting `policy_posterior` in that row.
