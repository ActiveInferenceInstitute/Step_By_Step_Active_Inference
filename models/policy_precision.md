# Two-policy precision update

## GNNSection

ActInfPOMDP

## GNNVersionAndFlags

GNN v1

## ModelName

Two-policy precision update

## ModelAnnotation

Two policies have the same uniform starting weights in both panels of Figure 9.
F compares their variational evidence. G_agreement and G_disagreement are the two displayed
expected-free-energy vectors. E_habit is an explicitly supplemental nonuniform comparison.
This fixed-input experiment exercises the policy and precision updates at one observation,
so it requires no hidden-state likelihood or transition tensors.

Source: [Smith, Friston, and Whyte (2022), Figure 9](https://doi.org/10.1016/j.jmp.2021.102632).
The accompanying recurrence is documented in [the publication-era precision driver](
https://github.com/rssmith33/Active-Inference-Tutorial-Scripts/blob/20a3c06456dec925a6b2f4bcdf3b1639ed5cfafb/EFE_Precision_Updating.m).

## StateSpaceBlock

E[2,type=float]
E_habit[2,type=float]
G_agreement[2,type=float]
G_disagreement[2,type=float]
F[2,type=float]
pi[2,type=float]
beta[1,type=float]
gamma[1,type=float]

## Connections

E>pi
E_habit>pi
F>pi
G_agreement>pi
G_disagreement>pi
gamma>pi
pi>beta
beta>gamma

## InitialParameterization

E={(0.5, 0.5)}

E_habit={(0.85, 0.15)}

G_agreement={(10, 9)}

G_disagreement={(1, 9)}

F={(20, 1)}

## Equations

pi0 = softmax(log(E) - gamma * G)
pi = softmax(log(E) - gamma * G - F)
G_error = dot(pi - pi0, -G)
beta_next = beta + (beta_prior - beta - G_error) / psi
gamma = 1 / beta

## Time

Static

## ModelParameters

beta: 1
psi: 2
iterations: 16
source_commit: 20a3c06456dec925a6b2f4bcdf3b1639ed5cfafb

## Footer

Two-policy precision update - GNN companion model for the Step-by-Step Active Inference tutorial.
