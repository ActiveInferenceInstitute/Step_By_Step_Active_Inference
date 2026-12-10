# Neighbor messages and middle-epoch prediction error

## GNNSection

ActInfPOMDP

## GNNVersionAndFlags

GNN v1

## ModelName

Neighbor messages and middle-epoch prediction error

## ModelAnnotation

Two latent states and observations at three epochs. At the middle epoch the first outcome is observed. The forward and backward transitions differ. Initial marginal beliefs are uniform.

ObservedOutcomes are zero-based indices for the conditioned observations in [Section 2.4](https://doi.org/10.1016/j.jmp.2021.102632).

## StateSpaceBlock

A[2,2,type=float]
D[2,type=float]
B_past[2,2,type=float]
B_future[2,2,type=float]
s[2,1,type=float]
o[2,1,type=int]

ObservedOutcomes[1,type=int]

## Connections

D>s
s-A
A-o
s-B_past
s-B_future

ObservedOutcomes>o

## InitialParameterization

A={
    (0.8, 0.4),
    (0.2, 0.6)
}

D={(0.5, 0.5)}

B_past={
    (0.9, 0.2),
    (0.1, 0.8)
}

B_future={
    (0.2, 0.3),
    (0.8, 0.7)
}

ObservedOutcomes={(0)}

## Time

Dynamic
DiscreteTime=t
ModelTimeHorizon=3

## ModelParameters

num_hidden_states: 2
num_obs: 2
num_timesteps: 3

## Footer

Neighbor messages and middle-epoch prediction error - GNN companion model for the Step-by-Step Active Inference tutorial.
