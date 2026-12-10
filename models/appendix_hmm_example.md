# Appendix B alternating hidden states

## GNNSection

ActInfPOMDP

## GNNVersionAndFlags

GNN v1

## ModelName

Appendix B alternating hidden states

## ModelAnnotation

Binary hidden state and binary observation. Likelihood columns are conditional on the hidden state.

ObservedOutcomes are zero-based indices for the conditioned observations in [Appendix B, Example 2](https://doi.org/10.1016/j.jmp.2021.102632).

## StateSpaceBlock

A[2,2,type=float]
D[2,type=float]
s[2,1,type=float]
o[2,1,type=int]
B[2,2,type=float]
s_next[2,1,type=float]

ObservedOutcomes[2,type=int]

## Connections

D>s
s-A
A-o
s-B
B>s_next

ObservedOutcomes>o

## InitialParameterization

A={
    (0.8, 0.2),
    (0.2, 0.8)
}

D={(0.75, 0.25)}

B={
    (0.0, 1.0),
    (1.0, 0.0)
}

ObservedOutcomes={(0, 1)}

## Equations

q(s_tau) = softmax(0.5 log(m_past + epsilon) + 0.5 log(m_future + epsilon) + log(A.T o_tau + epsilon))
m_past = D if tau=1 else B q(s_(tau-1))
m_future = normalize(B.T) q(s_(tau+1)) before the end of the trial

## Time

Dynamic
DiscreteTime=t
ModelTimeHorizon=2

## ModelParameters

num_hidden_states: 2
num_obs: 2
num_timesteps: 2
hand_calc_log_epsilon: 0.01

## Footer

Appendix B alternating hidden states - GNN companion model for the Step-by-Step Active Inference tutorial.
