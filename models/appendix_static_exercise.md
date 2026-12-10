# Appendix B static exercise

## GNNSection

ActInfPOMDP

## GNNVersionAndFlags

GNN v1

## ModelName

Appendix B static exercise

## ModelAnnotation

Binary hidden state and binary observation. Likelihood columns are conditional on the hidden state.

ObservedOutcomes are zero-based indices for the conditioned observations in [Appendix B, Exercise 1](https://doi.org/10.1016/j.jmp.2021.102632).

The published hand answer uses exact Bayes. The companion script uses the same inputs with an additive 0.01 inside each logarithm. The script scenario reads this offset separately.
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
    (0.8, 0.2),
    (0.2, 0.8)
}

D={(0.75, 0.25)}

ObservedOutcomes={(0)}

## Equations

q(s|o) = softmax(log(D) + log(A.T o))

## Time

Static

## ModelParameters

num_hidden_states: 2
num_obs: 2
num_timesteps: 1
hand_calc_log_epsilon: 0.01

## Footer

Appendix B static exercise - GNN companion model for the Step-by-Step Active Inference tutorial.
