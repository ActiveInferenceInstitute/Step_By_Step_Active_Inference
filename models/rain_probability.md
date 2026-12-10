# Cloud and rain probability

## GNNSection

ActInfPOMDP

## GNNVersionAndFlags

GNN v1

## ModelName

Cloud and rain probability

## ModelAnnotation

The hidden state is either cloudy or clear. The observation is rain or no rain.
The likelihood rows index rain and no rain, and the columns index cloudy and clear.
The same generative model yields conditional, joint and posterior probabilities by evaluating both outcomes.
Source: [Smith, Friston, and Whyte (2022), Appendix A, Tables A.1–A.3](https://doi.org/10.1016/j.jmp.2021.102632).

## StateSpaceBlock

A[2,2,type=float]
D[2,type=float]
s[2,1,type=float]
o[2,1,type=int]

## Connections

D>s
s-A
A-o

## InitialParameterization

A={
    (0.60, 0.01),
    (0.40, 0.99)
}

D={(0.70, 0.30)}

## Equations

Joint(o,s) = A[o,s] * D[s]
Evidence(o) = sum_s Joint(o,s)
Posterior(s|o) = Joint(o,s) / Evidence(o)

## Time

Static

## ModelParameters

num_hidden_states: 2
num_obs: 2
num_timesteps: 1

## Footer

Cloud and rain probability - GNN companion model for the Step-by-Step Active Inference tutorial.
