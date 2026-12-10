# Figure 5 static perception

## GNNSection

ActInfPOMDP

## GNNVersionAndFlags

GNN v1

## ModelName

Figure 5 static perception

## ModelAnnotation

The top-left panel of [Smith, Friston, and Whyte, Figure 5](https://doi.org/10.1016/j.jmp.2021.102632) gives two equally probable states and likelihood columns (0.9, 0.1) and (0.2, 0.8). `ObservedOutcomes` uses zero-based indices. The observed category is the first likelihood row.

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
    (0.9, 0.2),
    (0.1, 0.8)
}

D={(0.5, 0.5)}

ObservedOutcomes={(0)}

## Equations

q(s|o) = softmax(log(D) + log(A.T o))
p(o) = sum_s A[o,s] D[s]

## Time

Static

## ModelParameters

num_hidden_states: 2
num_obs: 2
num_timesteps: 1

## Footer

Figure 5 static perception - GNN companion model for the Step-by-Step Active Inference tutorial.
