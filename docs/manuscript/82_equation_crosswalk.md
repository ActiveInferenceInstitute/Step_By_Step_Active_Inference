# Appendix C. Equation crosswalk {#equations .unnumbered}

The numbers in this appendix refer to the source tutorial [@smith2022tutorial]. Write $q_\pi$ for a policy-conditioned predictive or approximate distribution, {{NOTATION_SOFTMAX}} for softmax, {{NOTATION_PREFERENCE_PROBABILITY}} for normalized outcome preferences, and $\langle f\rangle_q$ for expectation. The [coverage ledger](../coverage.json) links cases to their numerical evidence.

## C.1. Inference and scoring {.unnumbered}

| Paper equation | Equivalent form and interpretation |
|:--|:--|
| (1) | $p(s\mid o,m)=p(o\mid s,m)p(s\mid m)/p(o\mid m)$. The perception traces expose the weights and denominator. |
| (2) | $p(o,s)=p(o\mid s)p(s)$. The pointwise product gives the joint. |
| (3) | $p(o,s,\pi)=p(\pi)p(s\mid\pi)p(o\mid s,\pi)$. The joint includes a policy variable. |
| (4) | $F=\sum_s q(s)\log[q(s)/p(o,s)]$. Figure 3 scores alternative beliefs with this functional. |
| (5) | $F=D_{\mathrm{KL}}(q(s)\Vert p(s\mid o))-\log p(o)$. The variational bound is tight at the exact posterior. |
| (6) | $D_{\mathrm{KL}}(q\Vert p)=\sum_xq_x\log(q_x/p_x)$. Zero-weight terms contribute zero. |
| (7) | For $z=(s,\pi)$, $-\log p(o)=-\log\langle p(o,z)/q(z)\rangle_q$ when $q$ is positive on every entry with $p(o,z)>0$. Cancel $q$ inside the sum over its support. |
| (8) | $D_{\mathrm{KL}}(q\Vert p)=-\langle\log[p(x)/q(x)]\rangle_q$ by the reciprocal identity. |
| (9) | Jensen gives $-\log\langle p(o,z)/q(z)\rangle_q\le -\langle\log[p(o,z)/q(z)]\rangle_q=F$. Negative log is convex. |
| (10) | $F_\pi=\langle\log[q(s\mid\pi)/p(o,s\mid\pi)]\rangle_{q_\pi}$. Factor the joint into prior and likelihood to obtain complexity minus accuracy. |
| (11) | Factor the same joint into posterior and evidence to obtain $F_\pi=D_{\mathrm{KL}}(q_\pi(s)\Vert p(s\mid o,\pi))-\log p(o\mid\pi)$. |
| (12) | $G_\pi=\langle\log q_\pi(s)-\log p(o,s\mid\pi)\rangle_{q_\pi(o,s)}$. The later decomposition replaces the outcome-evidence term by preferences and approximates the state posterior inside the log with its predictive counterpart. |
| (13) | $G_\pi=D_{\mathrm{KL}}(q_\pi(o)\Vert {{SYMBOL_PREFERENCE_PROBABILITY}}(o))+\langle H[p(o\mid s)]\rangle_{q_\pi(s)}$ at one epoch, for the preference-based objective with a fixed likelihood and $q_\pi(o,s)=p(o\mid s)q_\pi(s)$. |
| (14) | Multiply policy probability and the initial-state prior by each likelihood and each controlled transition. The [model chapter](#pomdp) gives the multi-modality product. |
| (15) | The displayed product with $q(\pi)$ is the joint $q(s_{1:T},\pi)$. For the conditional posterior on the left of the source equation use $q(s_{1:T}\mid\pi)=\prod_\tau q(s_\tau\mid\pi)$, with dependence on observations implicit. |

: Source equations (1)–(15) for inference and scoring. {#tbl:source_inference}

## C.2. Time and decision updates {.unnumbered}

For one policy, use $s_\tau$ for its current belief vector at epoch $\tau$. Let $f_\tau=B_{\pi,\tau-1}s_{\tau-1}$, $b_\tau=B_{\pi,\tau}^{\top}s_{\tau+1}$, $b_\tau^\dagger=B_{\pi,\tau}^{\dagger}s_{\tau+1}$, and $L_\tau=A^{\top}o_\tau$. Replace $f_1$ with $D$ at the first state. Log likelihood contributions add across observed modalities.

| Paper equation | Equivalent form and interpretation |
|:--|:--|
| (16) | The printed matrix form combines $\log f_\tau+\log b_\tau+\log L_\tau$ under softmax. The expected-log message derivation averages log factors, which can differ from logs of averages. Compare both HMM variants. |
| (17) | Observed log evidence under a policy is $\log\sum_s p(o_\tau,s\mid\pi)$. Exact HMM evidence is a small-state reference. |
| (18) | For future observations take $\langle\log\sum_s p(o_{>t},s\mid\pi)\rangle_{q_\pi}$. Marginalize the hidden states before taking the log. |
| (19) | The state-conditioned cost $F_\pi$ approximates negative observed log evidence. Equation (11) gives the gap. |
| (20) | The paper motivates $G$ through negative expected future log evidence. The implemented prospective score incorporates preferences and information gain as in Eq. (13). |
| (21) | Multiply the prior, retrospective and prospective messages. The source assigns $F$ and $G$ to the log messages. In Eq. (22)'s cost convention these messages are proportional to $\exp(-F)$ and $\exp(-G)$. |
| (22) | At unit expected-free-energy precision, $\pi=\sigma(\log E-F-G)$. The decision traces weight $G$ by the declared $\gamma$. |
| (23) | Marginal-message target $\sigma(\tfrac12[\log f_\tau+\log b_\tau^\dagger]+\log L_\tau)$. The dagger is the column-normalized transpose. Only the transition terms carry a factor of one half. |
| (24) | Subtract current $\log s_{\pi,\tau}$ from the score inside softmax in Eq. (23). The prediction-error trace also gives the supplementary script's backward softmax convention. |
| (25) | Add the prediction error to $v_{\pi,\tau}$ for a unit step. The numerical solver uses a scaled, centered error. The centering cancels during normalization. |
| (26) | $s_{\pi,\tau}=\sigma(v_{\pi,\tau})$. A common additive shift leaves the normalized activities unchanged. |
| (27) | Let $x=A\,s_{\pi,\tau}$ and $\mathrm{H}_j=-\sum_i A_{ij}\log A_{ij}$. The prospective signal is $x^\top(\log x-\log {{SYMBOL_PREFERENCE_PROBABILITY}})+\mathrm{H}^\top s_{\pi,\tau}$. Expanding $\mathrm{H}$ gives the matrix expression. |
| (28) | $p(u\mid\alpha)=\sigma_u(\alpha\log m_u)$, where $m_u$ is the mass of policies prescribing $u$ at the current decision. See [@eq:action_marginal_precision] for the equivalent normalized powers. |

: Source equations (16)–(28) for temporal and decision updates. {#tbl:source_updates}

The explore–exploit simulations evaluate a finite policy list using separate state marginals for each policy across the trial. The HMM scenarios expose the same distinction between represented epoch and observation time in small examples. The [fitting chapter](#fitting) records its replay and evidence conventions. Neural visualizations use declared projections and simulated channels.

## C.3. Learning and parameter information {.unnumbered}

| Paper equation | Equivalent form and interpretation |
|:--|:--|
| (29) | The Dirichlet log density is $\log\Gamma(\sum_i a_i)-\sum_i\log\Gamma(a_i)+\sum_i(a_i-1)\log\theta_i$. The source writes $\alpha_i$ for these concentrations. Here $a_i$ distinguishes them from action precision. |
| (30) | For one-hot $x$, $\prod_i\theta_i^{x_i}=\theta_j$ for observed class $j$. The one-hot factorials are all one. |
| (31) | Adding the exponent from Eq. (30) to the prior exponent yields $\theta\mid x,a\sim\mathrm{Dir}(a+x)$. |
| (32) | A distribution over the initial-state vector $D$ is $\mathrm{Dir}(d)$. The published article numbers this display (32). The author manuscript in [PubMed Central](https://pmc.ncbi.nlm.nih.gov/articles/PMC8956124/) labels it (31) a second time. |
| (33) | The two-context task uses two components of the concentration vector $d$. Normalizing them gives the categorical mean $D$. The published article numbers this display (33). The author manuscript labels it (32) and prints no (33). These rows follow the published numbering. |
| (34) | $d_{\mathrm{next}}=\omega d+\eta s_1$ on the supported entries. The stable and reversal scenarios trace concentrations across trials. |
| (35) | Assign a Dirichlet density to column $A_{\cdot j}$ using $a_{\cdot j}$. |
| (36) | With three outcomes and two states the count array $a$ has three rows and two columns. Its normalized columns give the likelihood mean. |
| (37) | $a_{\mathrm{next}}=\omega a+\eta\sum_\tau o_\tau s_\tau^\top$. The outer product allocates expected evidence to an outcome row. |
| (38) | Subtract $\langle D_{\mathrm{KL}}(q(A\mid o,s)\Vert q(A))\rangle_{q_\pi(o,s)}$ from risk plus ambiguity. This is expected information about the likelihood parameters. |
| (39) | The additional matrix term subtracted from $G$ is $(A s_{\pi,\tau})^\top W s_{\pi,\tau}$, summed over predicted times. |
| (40) | For supported entries, $W_{ij}=\tfrac12(1/a_{ij}-1/\sum_k a_{kj})$. Multiplying $a$ by ten keeps $A$ fixed and divides $W$ by ten. See the novelty trace. |

: Source equations (29)–(40) for learning and novelty. {#tbl:source_learning}

## C.4. Source Table 2 update rows {.unnumbered}

| Source row | Recipe |
|:--|:--|
| Initial state | Use $D$ for the forward message in Eq. (23). Subtract current log belief for Eq. (24), or directly normalize the target in the hand exercises. |
| Later states | Use both transitions in Eq. (23) at an interior time. At the terminal boundary the hand calculation omits the backward term and keeps the forward half weight. The publication-era script uses full forward weight there. |
| Policy prior and posterior | Use $\pi_0=\sigma(\log E-\gamma G)$ and $\pi=\sigma(\log E-F-\gamma G)$. Marginalize policies before applying action precision. |
| Expected free energy | Sum Eq. (27) over the forecast horizon. Risk plus ambiguity is the equivalent fixed-likelihood form. |
| Marginal free energy | The single-factor Table 2 form uses $F_\pi=\sum_\tau s_{\pi,\tau}^{\top}(\log s_{\pi,\tau}-\ell_{\pi,\tau})$, with $\ell_{\pi,\tau}$ from [@eq:marginal_messages]. The multi-factor script applies its own boundary weights and likelihood-counting correction. |
| Expected-free-energy precision | A shape-one Gamma with rate $\beta$ has mean $\gamma=1/\beta$. Iterate $g=(\pi-\pi_0)^\top(-G)$ and $\beta\leftarrow\beta-(\beta-\beta_0+g)/\psi$. Recompute $\gamma$ and compare signs in the precision trace. |

: Crosswalk for source Table 2. {#tbl:source_table_two}
