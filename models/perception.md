# Two-state perception

## GNNSection

ActInfPOMDP

## GNNVersionAndFlags

GNN v1

## ModelName

Two-state perception

## ModelAnnotation

The shape hypotheses are concave and convex. Figure 1 illustrates how a directional cue updates the prior [0.45, 0.55].

ObservedOutcomes are zero-based indices for the conditioned observations in [Figure 1](https://doi.org/10.1016/j.jmp.2021.102632).

After comparing the baseline with the run that conditions on outcome 1,
recover the prior by averaging over the two possible observations. Read
`evidence` (P(o), counted once per outcome) and `posterior` (P(s|o), in
concave, convex order) from each run's `traces/perception.jsonl`, not the
rounded values in the comparison report. Both runs must use the same A
and D; only the conditioned observation changes.

- Outcome 0: P(o=0) = 0.46, P(s|o=0) = (0.405/0.46, 0.055/0.46).
- Outcome 1: P(o=1) = 0.54, P(s|o=1) = (0.045/0.54, 0.495/0.54).

Multiply each posterior by its evidence and add component by component:
(0.405 + 0.045, 0.055 + 0.495) = (0.45, 0.55) = D. In general, each
product P(o) P(s|o) is A[o,s] D[s]; summing over all outcomes recovers
D[s] because each column of A sums to one. Only outcomes with positive
evidence have a defined posterior; zero-evidence outcomes contribute no
joint mass. This recovers the prior from the full weighted set, not from a
single posterior. Giving both posteriors weight 0.5 instead yields about
(0.481884, 0.518116), which does not recover D.

## StateSpaceBlock

A[2,2,type=float]
D[2,type=float]
s[2,1,type=float]
o[2,1,type=int]

ObservedOutcomes[1,type=int]

## Connections

D>s
s-A
A-o

ObservedOutcomes>o

## InitialParameterization

A={
    (0.9, 0.1),
    (0.1, 0.9)
}

D={(0.45, 0.55)}

ObservedOutcomes={(0)}

## Equations

P(s|o) = A[o,s] D[s] / sum_s A[o,s] D[s]
F(q) = KL(q || P(s|o)) - ln P(o)

## Time

Static

## ModelParameters

num_hidden_states: 2
num_obs: 2
num_timesteps: 1

## Footer

Two-state perception - GNN companion model for the Step-by-Step Active Inference tutorial.
