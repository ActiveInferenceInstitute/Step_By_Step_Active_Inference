# Appendix D. Crosswalk to source Appendix A {#appendix-equations .unnumbered}

The three weather tables put the elementary identities into numbers. The identities below follow the source's Appendix A, including its examples of the gamma recurrence [@smith2022tutorial, pp. 53–57].

| Paper equation | Equivalent form |
|:--|:--|
| (A.1) | $p(a)=p(a,b)+p(a,\neg b)$ by summing over alternatives. |
| (A.2) | $p(a\mid b)p(b)=p(a,b)=p(b\mid a)p(a)$ by factoring the joint both ways. |
| (A.3) | $p(b\mid a)=p(a,b)/p(a)$ if $p(a)>0$. |
| (A.4) | Insert the first factorization of Eq. (A.2) into Eq. (A.3) to obtain Bayes' rule. |
| (A.5) | Conditioning the sum rule on $c$ gives $p(a\mid c)=p(a,b\mid c)+p(a,\neg b\mid c)$. |
| (A.6) | The conditional joint is $p(a,b\mid c)=p(a\mid b,c)p(b\mid c)$. |
| (A.7) | $\log p(a,b)=\log p(b\mid a)+\log p(a)$. |
| (A.8) | Rearranging Eq. (A.7) recovers the log conditional. |
| (A.9) | Expand $D_{\mathrm{KL}}(q(s)\Vert p(s\mid o))$ using Eq. (6). |
| (A.10) | Substitute the normalized joint $p(o,s)/p(o)$ for $p(s\mid o)$. At each state the ratio becomes $q(s)p(o)/p(o,s)$. |
| (A.11) | Pull the common $\log p(o)$ term out of the sum in Eq. (A.10), giving $D_{\mathrm{KL}}=F+\log p(o)$. |
| (A.12) | Expand Eq. (12), replace the outcome term by $P_C$, and use Bayes' rule for the predictive posterior. The six steps are below. |
| (A.13) | Group the predictive joint sum from Eq. (A.12) first by $o$ and then by $s$. The first grouping gives outcome risk and the second gives expected likelihood entropy. |
| (A.14) | Add uncertain likelihood parameters $A$ inside both terms of Eq. (12). Factoring $q(s,A\mid\pi)\approx q(s\mid\pi)q(A)$ yields the parameter information in Eq. (38). |
| (A.15) | $\sigma_i(\gamma x)=\exp(\gamma x_i)/\sum_j\exp(\gamma x_j)$. Subtract the largest scaled input before exponentiating. |
| (A.16) | The gamma function is $\Gamma(z)=\int_0^\infty x^{z-1}e^{-x}\,dx$ for positive real $z$. |
| (A.17) | For positive integers $n$, the integral satisfies $\Gamma(n)=(n-1)!$. |
| (A.18) | Integrating $\Gamma(z+1)$ by parts gives $[-x^z e^{-x}]_0^\infty+z\int_0^\infty x^{z-1}e^{-x}\,dx$. |
| (A.19) | At positive $z$ both boundary terms in Eq. (A.18) vanish. Therefore $\Gamma(z+1)=z\Gamma(z)$. |
| (A.20) | $\Gamma(3)=2\Gamma(2)=2!$. The next two lines apply the recurrence to get $\Gamma(4)=3!$ and $\Gamma(5)=4!$. |

: Source Appendix A equations. {#tbl:source_appendix}

## D.1. Parent-qualified line labels {.unnumbered}

The source reuses L2–L6 under several equations. These labels refer to the derivation of A.12. Let $Q=q_\pi(o,s)$, $Q_s=q_\pi(s)$ and $Q_{s\mid o}=q_\pi(s\mid o)$.

| Line | Operation |
|:--|:--|
| A.12/L1 | Start from $G=\langle\log Q_s-\log p(o,s\mid\pi)\rangle_Q$. |
| A.12/L2 | Write the joint inside the second logarithm as $p(s\mid o,\pi)p(o\mid\pi)$ and split the expectation. |
| A.12/L3 | Use the predictive-posterior approximation and replace the outcome term by $\langle\log {{SYMBOL_PREFERENCE_PROBABILITY}}\rangle_{Q(o)}$. |
| A.12/L4 | Rewrite the state term as $-\langle\log Q_{s\mid o}-\log Q_s\rangle_Q$. This subtracts information gained about the state. |
| A.12/L5 | Apply Bayes' rule inside the ratio to obtain $\langle\log Q(o)-\log Q(o\mid s)\rangle_Q$. |
| A.12/L6 | Combine the first log with the preference term to get risk and collect the second log as expected likelihood entropy. |

: Parent-qualified derivation steps for source equation (A.12). {#tbl:source_resolved_lines}

The shorter line chains use the same operations. In Eq. (10)/L2–L4 expand the log ratio, factor the joint, then identify complexity and accuracy. In Eq. (11)/L2 separate the evidence before identifying the posterior KL. In Eq. (14)/L2 condition the trajectory on the policy and in L3 replace each categorical factor with its one-hot matrix contraction. In A.10/L2–L3 move the evidence into the numerator and take it outside the sum. In A.13/L2–L6 combine log ratios, factor the predictive joint, interchange sums, and recognize the KL and expected entropy. In A.14/L2–L6 split the joint into outcome, state, and parameter terms, substitute predictive posteriors, then separate preference value from state and parameter information.

A.17/L2–L4 evaluates the shifted factorial at $n=2,3,4$. A.18/L2 writes out the limits at zero and infinity. A.19/L2 identifies the remaining integral as $\Gamma(z)$. A.20/L2–L3 applies the resulting recurrence to $\Gamma(4)$ and $\Gamma(5)$.
