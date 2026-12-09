# Appendix B static worked model

## GNNSection

ActInfPOMDP

## GNNVersionAndFlags

GNN v1

## ModelName

Appendix B static worked model

## ModelAnnotation

Binary hidden state and binary observation. Likelihood columns are conditional on the hidden state.

ObservedOutcomes are zero-based indices for the conditioned observations in [Appendix B, Example 1](https://doi.org/10.1016/j.jmp.2021.102632).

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
    (0.9, 0.3),
    (0.1, 0.7)
}

D={(0.5, 0.5)}

ObservedOutcomes={(0)}

## Equations

q(s|o) = softmax(log(D) + log(A.T o))

## Time

Static

## ModelParameters

num_hidden_states: 2
num_obs: 2
num_timesteps: 1

## Footer

Appendix B static worked model - GNN companion model for the Step-by-Step Active Inference tutorial.
