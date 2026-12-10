# Auditory sequence and report

## GNNSection

ActInfPOMDP_Hierarchical

## GNNVersionAndFlags

GNN v1

## ModelName

Auditory sequence and report

## ModelAnnotation

The upper-level factors are sequence (all high, all low, high with a low deviant, low with a high deviant), trial phase (six epochs), and report (null, same, different).
The sequence may differ on tone four. The report remains null until the last transition. Feedback is null, incorrect or correct.
Likelihood axes are (outcome, sequence, phase, report), with tone independent of report. Transition axes are (next, previous, action). Deterministic singleton actions have their final axis omitted.
V_controls is indexed by (transition, policy, factor). Policies 0 and 1 report same and different respectively at the final transition.
C_tone and C_feedback_time are raw time-dependent log preferences. C_feedback is the same feedback column at the report epoch.
The sequence, phase, and report initials for generation use D probabilities. Learning starts from the three separate d tensors.

The tone link has axes (lower tone state, upper tone outcome). Its matrix encodes the author's link selector [1 0]. Descending predictions give the lower empirical tone prior and the ascending message is the linked lower posterior. The report modality is unlinked.
The two source schedules each have nine high-with-low trials, then the repeated or all-high pattern. ScheduleControl is an explicitly included supplemental all-high comparison.

The paper's narrative uses a softened upper tone A. The pinned hierarchy script constructs the softened concentrations, but names the field a2. The pinned solver only reads a, so the literal authored field leaves the upper A deterministic. The top-down link writes lower D, while the lower fit prefers d where present. The source records both intended and literal settings so the runtime can report these discrepancies.
The tone precision and concentration scale are authored parameters used to construct the optional corrected upper a. Feedback concentrations are 100 × the deterministic feedback likelihood.

Source: [Smith, Friston, and Whyte (2022), Section 6](https://doi.org/10.1016/j.jmp.2021.102632).
Companion: [hierarchy driver and its field assignments](
https://github.com/rssmith33/Active-Inference-Tutorial-Scripts/blob/20a3c06456dec925a6b2f4bcdf3b1639ed5cfafb/Step_by_Step_Hierarchical_Model.m)
and [solver with defaults, field lookup, and cross-level messaging](
https://github.com/rssmith33/Active-Inference-Tutorial-Scripts/blob/20a3c06456dec925a6b2f4bcdf3b1639ed5cfafb/spm_MDP_VB_X_tutorial.m).


## StateSpaceBlock

A_tone[2,4,6,3,type=float]
A_feedback[3,4,6,3,type=float]
B_sequence[4,4,type=float]
B_phase[6,6,type=float]
B_report[3,3,3,type=float]
D_sequence[4,type=float]
D_phase[6,type=float]
D_report[3,type=float]
d_sequence[4,type=float]
C_feedback[3,type=float]
s_sequence[4,1,type=float]
s_phase[6,1,type=float]
s_report[3,1,type=float]
o_tone[2,1,type=int]
o_feedback[3,1,type=int]
u_report[1,type=int]

d_phase[6,type=float]
d_report[3,type=float]
C_tone[2,6,type=float]
C_feedback_time[3,6,type=float]
E[2,type=float]
V_controls[5,2,3,type=int]
ToneLink[2,2,type=float]
s_tone_lower[2,1,type=float]
ScheduleStandard[10,type=int]
ScheduleDeviant[10,type=int]
ScheduleControl[10,type=int]

## Connections

D_sequence>s_sequence
D_phase>s_phase
D_report>s_report
d_sequence>D_sequence
s_sequence-A_tone
s_phase-A_tone
s_report-A_tone
A_tone-o_tone
o_tone>ToneLink
ToneLink>s_tone_lower
s_tone_lower>ToneLink
s_sequence-A_feedback
s_phase-A_feedback
s_report-A_feedback
A_feedback-o_feedback
s_sequence-B_sequence
s_phase-B_phase
s_report-B_report
u_report-B_report
C_feedback>u_report

## InitialParameterization

A_tone={
    (((1, 1, 1), (1, 1, 1), (1, 1, 1), (1, 1, 1), (1, 1, 1), (1, 1, 1)), ((0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0)), ((1, 1, 1), (1, 1, 1), (1, 1, 1), (0, 0, 0), (1, 1, 1), (1, 1, 1)), ((0, 0, 0), (0, 0, 0), (0, 0, 0), (1, 1, 1), (0, 0, 0), (0, 0, 0))),
    (((0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0)), ((1, 1, 1), (1, 1, 1), (1, 1, 1), (1, 1, 1), (1, 1, 1), (1, 1, 1)), ((0, 0, 0), (0, 0, 0), (0, 0, 0), (1, 1, 1), (0, 0, 0), (0, 0, 0)), ((1, 1, 1), (1, 1, 1), (1, 1, 1), (0, 0, 0), (1, 1, 1), (1, 1, 1)))
}

A_feedback={
    (((1, 1, 1), (1, 1, 1), (1, 1, 1), (1, 1, 1), (1, 1, 1), (1, 0, 0)), ((1, 1, 1), (1, 1, 1), (1, 1, 1), (1, 1, 1), (1, 1, 1), (1, 0, 0)), ((1, 1, 1), (1, 1, 1), (1, 1, 1), (1, 1, 1), (1, 1, 1), (1, 0, 0)), ((1, 1, 1), (1, 1, 1), (1, 1, 1), (1, 1, 1), (1, 1, 1), (1, 0, 0))),
    (((0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 1)), ((0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 1)), ((0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 1, 0)), ((0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 1, 0))),
    (((0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 1, 0)), ((0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 1, 0)), ((0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 1)), ((0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 1)))
}

B_sequence={
    (1, 0, 0, 0),
    (0, 1, 0, 0),
    (0, 0, 1, 0),
    (0, 0, 0, 1)
}

B_phase={
    (0, 0, 0, 0, 0, 0),
    (1, 0, 0, 0, 0, 0),
    (0, 1, 0, 0, 0, 0),
    (0, 0, 1, 0, 0, 0),
    (0, 0, 0, 1, 0, 0),
    (0, 0, 0, 0, 1, 1)
}

B_report={
    ((1, 0, 0), (1, 0, 0), (1, 0, 0)),
    ((0, 1, 0), (0, 1, 0), (0, 1, 0)),
    ((0, 0, 1), (0, 0, 1), (0, 0, 1))
}

D_sequence={(0.25, 0.25, 0.25, 0.25)}

D_phase={(1, 0, 0, 0, 0, 0)}

D_report={(1, 0, 0)}

d_sequence={(1, 1, 1, 1)}

C_feedback={(0, -1, 1)}

d_phase={(100, 0, 0, 0, 0, 0)}

d_report={(100, 0, 0)}

C_tone={
    (0, 0, 0, 0, 0, 0),
    (0, 0, 0, 0, 0, 0)
}

C_feedback_time={
    (0, 0, 0, 0, 0, 0),
    (0, 0, 0, 0, 0, -1),
    (0, 0, 0, 0, 0, 1)
}

E={(0.5, 0.5)}

V_controls={
    ((0, 0, 0), (0, 0, 0)),
    ((0, 0, 0), (0, 0, 0)),
    ((0, 0, 0), (0, 0, 0)),
    ((0, 0, 0), (0, 0, 0)),
    ((0, 0, 1), (0, 0, 2))
}

ToneLink={
    (1, 0),
    (0, 1)
}

ScheduleStandard={(2, 2, 2, 2, 2, 2, 2, 2, 2, 2)}

ScheduleDeviant={(2, 2, 2, 2, 2, 2, 2, 2, 2, 0)}

ScheduleControl={(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)}

## Equations

D_tone[t] = A_tone[:, :, t] q_sequence[t-1]
q_sequence[t] = norm(P(o_tone | sequence, phase) q_sequence[t-1])
d_sequence_next = omega d_sequence + eta q_sequence_end

## Time

Dynamic
DiscreteTime=t
ModelTimeHorizon=6

## ModelParameters

num_factors: 3
num_modalities: 2
num_hidden_states: 72
num_obs: 6
num_actions: 3
num_timesteps: 6
eta: 1
omega: 1
precision: 2
log_floor: -4
alpha: 512
beta: 1
tau: 4
erp: 1
zeta: 3
chi: 0.015625
iterations: 16
log_epsilon: 1e-16
likelihood_concentration: 100
script_upper_concentrations_field: a2
solver_upper_concentrations_field: a
source_commit: 20a3c06456dec925a6b2f4bcdf3b1639ed5cfafb
B_tensor_order: next_previous_action

## Footer

Auditory sequence and report - GNN companion model for the Step-by-Step Active Inference tutorial.
