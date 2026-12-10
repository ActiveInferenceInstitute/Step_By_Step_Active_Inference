# Policy risk and ambiguity by hand

## GNNSection

ActInfPOMDP

## GNNVersionAndFlags

GNN v1

## ModelName

Policy risk and ambiguity by hand

## ModelAnnotation

Two single-epoch examples from Smith, Friston, and Whyte (2022), Section 2.4, Eq. (27), pp. 23–24. Risk and ambiguity use separate generative likelihoods. These examples supply policy-conditioned predictions to score rather than infer policies. Rows of each A matrix index outcome and columns index hidden state. Rows of each S matrix index hidden state and columns index hypothetical policy. P_risk is the normalized outcome preference and LogPreferenceOffset sets the exponent of the offset added inside its logarithm. Source: https://doi.org/10.1016/j.jmp.2021.102632.

## StateSpaceBlock

A_risk[2,2,type=float]
A_ambiguity[2,2,type=float]
S_risk[2,2,type=float]
S_ambiguity[2,2,type=float]
P_risk[2,type=float]
LogPreferenceOffset[1,type=float]
o_risk[2,2,type=float]
o_ambiguity[2,2,type=float]
cost_risk[2,type=float]
cost_ambiguity[2,type=float]

## Connections

S_risk-A_risk
A_risk>o_risk
o_risk>cost_risk
P_risk>cost_risk
LogPreferenceOffset>cost_risk
S_ambiguity-A_ambiguity
A_ambiguity>o_ambiguity
A_ambiguity>cost_ambiguity
S_ambiguity>cost_ambiguity

## InitialParameterization

A_risk={
    (0.9, 0.1),
    (0.1, 0.9)
}

S_risk={
    (0.9, 0.5),
    (0.1, 0.5)
}

P_risk={(1.0, 0.0)}

LogPreferenceOffset={(-16.0)}

A_ambiguity={
    (0.4, 0.2),
    (0.6, 0.8)
}

S_ambiguity={
    (0.9, 0.1),
    (0.1, 0.9)
}

## Equations

o_risk = A_risk S_risk
o_ambiguity = A_ambiguity S_ambiguity
cost_risk(pi) = sum_o o_risk(o,pi) (log o_risk(o,pi) - log(P_risk(o) + exp(LogPreferenceOffset)))
cost_ambiguity(pi) = sum_s S_ambiguity(s,pi) H(A_ambiguity(:,s))

## Time

Static

## ModelParameters

num_hidden_states: 2
num_obs: 2
num_timesteps: 1

## Footer

Policy risk and ambiguity by hand - GNN companion model for the Step-by-Step Active Inference tutorial.
