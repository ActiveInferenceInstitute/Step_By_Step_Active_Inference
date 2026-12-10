# Dirichlet strength and parameter information

## GNNSection

ActInfPOMDP

## GNNVersionAndFlags

GNN v1

## ModelName

Dirichlet strength and parameter information

## ModelAnnotation

Scale concentration mass while fixing each column mean. A choice can yield the same expected outcome yet have different learning value.

Source: [Smith, Friston, and Whyte (2022), Section 4.2 and equations 38–40](https://doi.org/10.1016/j.jmp.2021.102632).

## StateSpaceBlock

A[2,2,type=float]
D[2,type=float]
a[2,2,type=float]
s[2,1,type=float]
o[2,1,type=int]

## Connections

D>s
s-A
A-o

## InitialParameterization

A={
    (0.25, 0.5),
    (0.75, 0.5)
}

D={(0.9, 0.1)}

a={
    (0.25, 1),
    (0.75, 1)
}

## Equations

A = normalize_columns(a)
W = 0.5 (reciprocal(a) - reciprocal(column_sum(a)))
Novelty = (A s) dot (W s)

## Time

Static

## ModelParameters

num_hidden_states: 2
num_obs: 2
num_timesteps: 1

## Footer

Dirichlet strength and parameter information - GNN companion model for the Step-by-Step Active Inference tutorial.
