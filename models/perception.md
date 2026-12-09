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
