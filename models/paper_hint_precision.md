# Policy precision after the hint

## GNNSection

ActInfPOMDP

## GNNVersionAndFlags

GNN v1

## ModelName

Five-policy precision update after the hint

## ModelAnnotation

The five entries use the policy order of Smith, Friston, and Whyte (2022), Table 1. The input vectors are the rounded EFE and VFE costs printed on page 29. Table 2 and page 31 give the precision recurrence. This model specifies the policy-inference slice of the explore–exploit POMDP at observation time two. The surrounding state and observation model is explore_exploit.md.

## StateSpaceBlock

E[5,type=float]
F[5,type=float]
G[5,type=float]
pi_prior[5,type=float]
pi[5,type=float]
beta[1,type=float]
gamma[1,type=float]
beta_prior[1,type=float]
psi[1,type=float]

## Connections

E>pi_prior
G>pi_prior
E>pi
G>pi
F>pi
beta>gamma
gamma>pi
gamma>pi_prior
pi>beta
pi_prior>beta
beta_prior>beta
psi>beta

## InitialParameterization

E={(1, 1, 1, 1, 1)}
F={(17.0207, 1.7321, 1.7321, 17.0387, 17.0387)}
G={(12.505, 9.51, 12.5034, 12.505, 12.505)}
beta={(1)}
beta_prior={(1)}
psi={(2)}

## Equations

pi_prior = softmax(log E - gamma G)
pi = softmax(log E - F - gamma G)
G_error = dot(pi - pi_prior, -G)
beta_next = beta - (beta - beta_prior + G_error) / psi
gamma = 1 / beta

## Time

Static

## ModelParameters

num_hidden_states: 5
num_obs: 1
num_actions: 5
num_timesteps: 1
reference_doi: 10.1016/j.jmp.2021.102632
reference_pages: 29, 31

## Footer

Policy precision after the hint - GNN companion model for the Step-by-Step Active Inference tutorial.
