# Two-epoch message passing

## GNNSection

ActInfPOMDP

## GNNVersionAndFlags

GNN v1

## ModelName

Two-epoch message passing

## ModelAnnotation

Two latent states and two possible observations. The state persists across the two epochs. Both observed symbols select the first row of A in the paper companion example.

ObservedOutcomes are zero-based indices for the conditioned observations in [Appendix B, Exercise 2](https://doi.org/10.1016/j.jmp.2021.102632).

The Appendix B exercise uses one sweep per observation and a hand-calculation offset of 0.01. Message_passing_example.m instead adds exp(-16) inside each log and runs 16 sweeps. Its first example makes both observations available immediately. Its second reveals the observations one at a time.
## StateSpaceBlock

A[2,2,type=float]
D[2,type=float]
s[2,1,type=float]
o[2,1,type=int]
B[2,2,type=float]
s_next[2,1,type=float]

ObservedOutcomes[2,type=int]
ScriptMMPLogEpsilon[1,type=float]
ScriptMMPIterations[1,type=int]

## Connections

D>s
s-A
A-o
s-B
B>s_next

ObservedOutcomes>o

## InitialParameterization

A={
    (0.9, 0.1),
    (0.1, 0.9)
}

B={
    (1.0, 0.0),
    (0.0, 1.0)
}

D={(0.5, 0.5)}

ObservedOutcomes={(0, 0)}
ScriptMMPLogEpsilon={(1.1253517471925912e-7)}
ScriptMMPIterations={(16)}

## Equations

m_fwd[t] = B q[t-1]
m_back[t] = norm(B.T) q[t+1]
q[t] = softmax(log A[o[t]] + (log m_fwd[t] + log m_back[t])/2)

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

Two-epoch message passing - GNN companion model for the Step-by-Step Active Inference tutorial.
