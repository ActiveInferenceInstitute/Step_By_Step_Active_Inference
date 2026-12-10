# Figure 17 group model

## GNNSection

ActInfPOMDP

## GNNVersionAndFlags

GNN v1

## ModelName

Figure 17 Gaussian hierarchical model

## ModelAnnotation

The six subjects enter in the three-parameter Sim 5 cohort order of `explore_exploit.md`. Subject posterior coordinates are log alpha, log RS, and logit eta. The columns of X are intercept, centered group contrast, and centered age. GroupContrast records the author script's group coding. AgeDistribution stores the location and standard deviation of the simulated ages.

The group parameters b use effect-by-parameter order. The intercept prior mean comes from the first-level model. Group and age coefficients have zero prior means. The source PEB profile uses common full-rank first-level priors, one between-subject log-precision component per parameter, a beta scale of 16, and log-precision prior variance 1/16. The group means and uncertainties are inferred from the subject posterior summaries and individual log evidences. Automatic reduction adds posterior probabilities of coefficient inclusion. Bayesian model averaging uses 1,000 posterior draws.

Source: [Smith, Friston, and Whyte (2022), Figure 17 and Section 7](https://doi.org/10.1016/j.jmp.2021.102632).
Companion: [publication-era Sim 5 group driver](https://github.com/rssmith33/Active-Inference-Tutorial-Scripts/blob/20a3c06456dec925a6b2f4bcdf3b1639ed5cfafb/Step_by_Step_AI_Guide.m#L1378).

## StateSpaceBlock

GroupContrast[6,type=float]
AgeDistribution[2,type=float]
Age[6,type=float]
X[6,3,type=float]
b[3,3,type=float]
Lambda[3,3,type=float]
Theta[6,3,type=float]
Ep[6,3,type=float]
Cp[6,3,3,type=float]
F[6,type=float]
Pp[3,3,type=float]

## Connections

AgeDistribution>Age
GroupContrast>X
Age>X
X>Theta
b>Theta
Lambda>Theta
Theta>Ep
Theta>Cp
Theta>F
Ep>Pp
Cp>Pp
F>Pp

## InitialParameterization

GroupContrast={(1, 1, 1, -1, -1, -1)}

AgeDistribution={(30, 5)}

## Equations

Age_i = 30 + 5 z_i, z_i ~ N(0, 1)

X_i = [1, GroupContrast_i - mean(GroupContrast), Age_i - mean(Age)]

Theta_i | b, Lambda, X_i ~ N(X_i b, inv(Lambda))

## Time

Static

## ModelParameters

num_hidden_states: 3
num_obs: 3
num_timesteps: 1
bma_samples: 1000

## Footer

Figure 17 group model - GNN companion model for the Step-by-Step Active Inference tutorial.
