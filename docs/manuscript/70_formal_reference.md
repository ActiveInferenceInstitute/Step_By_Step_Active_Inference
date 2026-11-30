# Appendix A. Probability and model reference {#formal-reference .unnumbered}

## Prior, conditional, joint, and posterior {.unnumbered}

The article's weather example makes each normalization explicit. Let $c$ be cloudy and $r$ be raining. Supply $p(c)=0.7$, $p(r\mid c)=0.6$, and $p(r\mid\neg c)=0.01$. The complementary probabilities follow by subtraction from one. The diagram in [@fig:figure_a1] corresponds to source Figure A.1. The [weather GNN source](../models/rain_probability.md) and [compiled view](../compiled-models/rain_probability.json) supply inputs for the numerical tables.

![The highlighted overlap represents cloudy and rainy cases. A combines that overlap with the full sample space to give $P(\mathrm{cloudy},\mathrm{rain})=0.42$. B restricts the reference set to cloudy cases, so the same overlap gives $P(\mathrm{rain}\mid\mathrm{cloudy})=0.42/0.70=0.60$. The drawn areas are schematic. The numerical masses come from the worked example [@smith2022tutorial, fig. A.1, p. 53].](../figures/figure-a1.png){#fig:figure_a1 width=83% tag="A.1" alt="The cloudy-and-rainy overlap stays fixed when the reference set narrows to cloudy cases."}

[Conditional inputs](../tables/table-a1.csv) · [Joint and marginal values](../tables/table-a2.csv) · [Posteriors](../tables/table-a3.csv)

| Observed condition | Given cloudy | Given clear |
|:--|--:|--:|
| Raining | 0.60 | 0.01 |
| Dry | 0.40 | 0.99 |

: Weather likelihoods, corresponding to source Table A.1. {#tbl:weather_likelihood}

Multiplying each column in [@tbl:weather_likelihood] by its prior yields [@tbl:weather_joint]. Summing a row finds the observation evidence.

| Condition | Cloudy joint | Clear joint | Evidence |
|:--|--:|--:|--:|
| Raining | 0.420 | 0.003 | 0.423 |
| Dry | 0.280 | 0.297 | 0.577 |

: Weather joint probabilities and evidence, corresponding to source Table A.2. {#tbl:weather_joint}

Divide each joint entry by its row sum to obtain [@tbl:weather_posterior].

| Observation | Cloudy posterior | Clear posterior |
|:--|--:|--:|
| Raining | $0.420/0.423$ | $0.003/0.423$ |
| Dry | $0.280/0.577$ | $0.297/0.577$ |

: Weather posterior probabilities, corresponding to source Table A.3. {#tbl:weather_posterior}

The probability of observing rain under a cloudy sky is $0.6$. The probability of cloudy sky given the observed rain is about $0.993$. They divide the same joint mass by different totals.

The sum rule partitions the rain event into its cloudy and clear cases. The product rule makes each part a likelihood times a prior. These rules still apply on a restricted sample space, such as conditioning every term on a season. Ask which inputs would need to change to estimate the cloud posterior given that it is raining in winter. You would need the winter-specific cloud prior and both winter-specific rain likelihoods. The order of conditioning is part of the question [@smith2022tutorial, pp. 53–54].

## Calculate on a logarithmic scale {.unnumbered}

A natural logarithm turns a product into a sum. For rain and cloud the joint log probability is $\log(0.6)+\log(0.7)=\log(0.42)$. To obtain the cloud posterior from the joint, subtract the log evidence $\log(0.423)$. Exponentiating the resulting log probability yields $0.42/0.423$. To recover the evidence from the two log joint weights, exponentiate and sum the resulting probabilities, or apply a stable log-sum-exp to the log weights. Summing the two logs would compute the logarithm of their product. These operations explain why log messages can be added at a factor and why hidden alternatives still need to be summed in probability space [@smith2022tutorial, pp. 54–55].

Softmax normalizes exponentiated scores. With two scores $0,1$, precision $\gamma=0$ gives probabilities $(0.5,0.5)$, $\gamma=1$ gives approximately $(0.269,0.731)$, and $\gamma=2$ gives approximately $(0.119,0.881)$. Adding the same constant to both scores preserves all these distributions. Changing their difference changes the decision. In policy inference, $\gamma$ specifically weights the $-G$ term. An action distribution can have a separate precision [@smith2022tutorial, pp. 30–31, 56].

## Free energy bounds and probability geometry {.unnumbered}

For normalized categorical vectors, first take $p_i>0$ wherever $q_i>0$. Then $\log x \le x-1$ gives

$$
-D_{\mathrm{KL}}(q\|p)=\sum_{i:q_i>0}q_i\log(p_i/q_i)
\le \sum_{i:q_i>0}(p_i-q_i)\le 0.
$$ {#eq:kl_nonnegative}

The last inequality in [@eq:kl_nonnegative] uses the fact that $p$ can assign mass outside the support of $q$. Equality throughout requires $p=q$. If $q_i>0$ and $p_i=0$ for some category, the divergence is infinite. Entropy $H(q)=-\sum_iq_i\log q_i$ depends on one distribution. Cross-entropy satisfies $-\sum_iq_i\log p_i=H(q)+D_{\mathrm{KL}}(q\|p)$. Information gained from an observation can be measured as $D_{\mathrm{KL}}(q(s\mid o)\|q(s))$. Averaging this divergence over predicted observations gives mutual information.

If a continuous latent variable replaces the discrete state, replace sums by integrals with the same measure on both sides. The Dirichlet normalizer uses the gamma function, $\Gamma(x)=\int_0^\infty t^{x-1}e^{-t}\,dt$ for $x>0$. Integration by parts gives $\Gamma(x+1)=x\Gamma(x)$, which yields factorials at positive integers while permitting positive real concentration parameters.

**Check two limits.** A fair binary outcome has entropy $\log 2$ and a certain outcome has entropy $0$. If the forecast makes the outcome independent of the state, the average likelihood entropy equals the forecast entropy and the expected state information in [@eq:risk_ambiguity] vanishes. For the gamma recurrence, $\Gamma(1)=1$ since the integrand is $e^{-t}$ and its integral over the positive real line is $1$. The recurrence then gives $\Gamma(2)=1$, $\Gamma(3)=2$, and $\Gamma(4)=6$. Substitute $a=(2,2)$ in [@eq:dirichlet_density] to get a normalizer of $6$. Its two-category density is $6x(1-x)$ and integrates to $1$ on $[0,1]$. The same gamma function handles non-integer counts from belief-weighted updates [@smith2022tutorial, pp. 55–57].

## Inspect the exported traces {.unnumbered}

The tabular downloads collect model notation, update rules, output-field mappings, and worked probability tables. In any trace, keep beliefs distinct from their arguments. A policy probability indexes a member of the policy set. A state prediction indexes one hidden factor at one hypothesized time. An observation indexes one outcome modality. Consult the export's field descriptions and its GNN variable axes before reshaping it.

| Field family | Index or role | Immediate check |
|:--|:--|:--|
| Prior or posterior state | Factor, state, and time | Probabilities sum to one along the state axis |
| Policy prior and posterior | Candidate policy and observation time | Trace sign and scale of $F$, $G$, and $\gamma$ |
| Action distribution | Action and decision time | Sum the policy mass for each immediate action |
| Realized outcome | Modality and observed time | Align the cue and payoff with the realized location |
| Prediction error | Update iteration, state, and state time | Check the log floor and convergence rule |
| Simulated readout | Channel and modeled time | Confirm stated projection, units and subtraction direction |

: Trace field families and numerical checks. {#tbl:trace_field_families}
