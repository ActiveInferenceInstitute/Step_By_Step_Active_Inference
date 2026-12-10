# Auditory tone perception

## GNNSection

ActInfPOMDP

## GNNVersionAndFlags

GNN v1

## ModelName

Auditory tone perception

## ModelAnnotation

The lower-level hidden categories and observations are high and low tones.
The external process is deterministic. The agent's likelihood uses normalized concentrations a.
The initial a values are 100 times softmax(2 × log(A + exp(−4))) over the outcome axis.
D and d are uniform probabilities and the corresponding raw counts respectively.
The lower trial has one epoch and no overt choice. B is explicit so the hidden state and action axes are defined.

Source: [Smith, Friston, and Whyte (2022), Section 6](https://doi.org/10.1016/j.jmp.2021.102632).
Companion: [publication-era hierarchy driver](
https://github.com/rssmith33/Active-Inference-Tutorial-Scripts/blob/20a3c06456dec925a6b2f4bcdf3b1639ed5cfafb/Step_by_Step_Hierarchical_Model.m).


## StateSpaceBlock

A[2,2,type=float]
D[2,type=float]
s[2,1,type=float]
o[2,1,type=int]

B[2,2,type=float]
d_tone[2,type=float]

## Connections

B>s
d_tone>D
D>s
s-A
A-o

## InitialParameterization

A={
    (1.0, 0.0),
    (0.0, 1.0)
}

D={(0.5, 0.5)}

B={
    (1, 0),
    (0, 1)
}

d_tone={(1, 1)}

## Equations

A_agent = softmax(precision * log(A_process + exp(-4)), observation_axis)
P(tone|o) = norm(A_agent[o,tone] * D)

## Time

Static

## ModelParameters

num_hidden_states: 2
num_obs: 2
num_timesteps: 1
precision: 2
log_floor: -4
likelihood_concentration: 100
eta: 1
omega: 1
tau: 4
erp: 1
zeta: 3
chi: 0.015625
iterations: 16
log_epsilon: 1e-16
source_commit: 20a3c06456dec925a6b2f4bcdf3b1639ed5cfafb

## Footer

Auditory tone perception - GNN companion model for the Step-by-Step Active Inference tutorial.
