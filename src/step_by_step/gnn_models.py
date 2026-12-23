"""Read the authored model tensors through the pinned GNN extraction API."""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
from gnn.extract.pomdp_extractor import extract_pomdp_from_file
from gnn.extract.pomdp_state import GNNExtractionError
from scipy.special import softmax

from ._root import repository_root

MODELS = repository_root() / "models"


@cache
def load_model(name: str, path: Path | None = None) -> Any:
    """Read one project model. Runtime code treats the parsed fields as immutable."""
    if not name or Path(name).name != name:
        raise ValueError(f"invalid model name: {name!r}")
    source = MODELS / f"{name}.md" if path is None else path
    try:
        model = extract_pomdp_from_file(
            source,
            strict_validation=True,
            on_error="raise",
            insert_default_c=False,
            strict_probabilities=True,
        )
    except GNNExtractionError as error:
        raise ValueError(f"{source}: {error}") from error
    if model is None:
        raise ValueError(f"GNN extractor returned no model for {name}")
    return model


def _label(model: Any) -> str:
    """Name a model in error messages even when its ModelName section is empty."""
    return model.model_name or "The GNN model"


def tensor(model: Any, key: str, shape: tuple[int, ...]) -> np.ndarray:
    """Bind a named GNN tensor to the axes documented by its scenario."""
    matrices = model.matrices or {}
    parameters = model.initial_parameterization or {}
    if key not in parameters and key not in matrices:
        raise ValueError(f"{_label(model)} is missing {key}")
    try:
        value = np.asarray(parameters.get(key, matrices.get(key)), dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{_label(model)} {key} must be a rectangular array of numbers with shape {shape}"
        ) from error
    if len(shape) == 1 and value.shape == (1, shape[0]):
        value = value[0]
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"{_label(model)} {key} is {value.shape}, expected finite {shape}")
    value.flags.writeable = False
    return value


def stochastic(model: Any, key: str, shape: tuple[int, ...]) -> np.ndarray:
    """Validate conditional or prior probabilities along their first axis."""
    value = tensor(model, key, shape)
    if (value < 0).any() or not np.allclose(value.sum(axis=0), 1, rtol=0, atol=1e-12):
        raise ValueError(f"{_label(model)} {key} must be normalized along axis 0")
    return value


def _parameter(model: Any, key: str) -> Any:
    values = model.model_parameters or {}
    if key not in values:
        raise ValueError(f"{_label(model)} is missing ModelParameters value {key}")
    return values[key]


def _scalar(model: Any, key: str, *, minimum: float = 0, maximum: float = np.inf) -> float:
    raw = _parameter(model, key)
    try:
        value = float(raw)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{_label(model)} ModelParameters value {key} must be a number, not {raw!r}"
        ) from error
    if not np.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError(f"{_label(model)} {key} must be in [{minimum}, {maximum}]")
    return value


def _names(model: Any, key: str, count: int) -> list[str]:
    """Read a comma-separated list of tensor names and require the expected number."""
    names = [name.strip() for name in str(_parameter(model, key)).split(",")]
    if len(names) != count or not all(names):
        raise ValueError(
            f"{_label(model)} ModelParameters value {key} must list {count} tensor names "
            f"separated by commas, not {len(names)}"
        )
    return names


def _integer(model: Any, key: str) -> int:
    value = _scalar(model, key, minimum=1)
    if not value.is_integer():
        raise ValueError(f"{_label(model)} {key} must be an integer")
    return int(value)


def _indices(model: Any, key: str, shape: tuple[int, ...], *, upper: int) -> np.ndarray:
    value = tensor(model, key, shape)
    if (value < 0).any() or (value >= upper).any() or not np.equal(value, np.floor(value)).all():
        raise ValueError(f"{model.model_name} {key} is outside the integer range [0, {upper})")
    result = value.astype(int)
    result.flags.writeable = False
    return result


def observed_outcomes(model: Any, epochs: int | None = None) -> np.ndarray:
    """Read the zero-based observation fixture from an authored GNN document."""
    expected = _integer(model, "num_timesteps") if epochs is None else epochs
    return _indices(model, "ObservedOutcomes", (expected,), upper=_integer(model, "num_obs"))


def hand_calc_log_epsilon(model: Any) -> float:
    """Read the additive offset used in the appendix's hand calculation."""
    return _scalar(model, "hand_calc_log_epsilon", minimum=np.finfo(float).tiny)


def figure17_group_settings(subjects: int):
    """Bind the source cohort contrast, age prior, and averaging count from GNN."""
    model = load_model("figure17_group")
    contrast = tensor(model, "GroupContrast", (subjects,))
    age_prior = tensor(model, "AgeDistribution", (2,))
    if age_prior[1] <= 0 or not np.ptp(contrast):
        raise ValueError(
            "Figure 17 group design requires positive age SD and a nonconstant contrast"
        )
    return contrast, age_prior, _integer(model, "bma_samples")


def _counts(model: Any, key: str, size: int) -> np.ndarray:
    value = tensor(model, key, (size,))
    if (value < 0).any() or value.sum() <= 0:
        raise ValueError(f"{model.model_name} {key} requires nonnegative counts and positive mass")
    return value


def _softened_likelihood(model: Any, process: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    precision = _scalar(model, "precision", minimum=np.finfo(float).tiny)
    floor = np.exp(_scalar(model, "log_floor", minimum=-100, maximum=0))
    strength = _scalar(model, "likelihood_concentration", minimum=np.finfo(float).tiny)
    likelihood = softmax(precision * np.log(process + floor), axis=0)
    counts = strength * likelihood
    counts.flags.writeable = False
    likelihood.flags.writeable = False
    return likelihood, counts


@dataclass(frozen=True)
class ExplorationScenario:
    trials: int
    reversal_after: int

    def uses_reversed_context(self, trial_index: int) -> bool:
        return bool(self.reversal_after and trial_index >= self.reversal_after)


@dataclass(frozen=True)
class ExplorationModel:
    likelihoods: tuple[np.ndarray, ...]
    process_likelihoods: tuple[np.ndarray, ...]
    behavior_transition: np.ndarray
    process_behavior_transition: np.ndarray
    context_transition: np.ndarray
    process_context_transition: np.ndarray
    behavior_prior: np.ndarray
    process_behavior_prior: np.ndarray
    context_prior: np.ndarray
    process_context_prior: np.ndarray
    process_context_prior_reversed: np.ndarray
    initial_counts: np.ndarray
    initial_behavior_counts: np.ndarray
    policy_controls: np.ndarray
    habit_prior: np.ndarray
    preferences: tuple[np.ndarray, ...]
    win_basis: np.ndarray
    horizon: int
    scenarios: Mapping[int, ExplorationScenario]
    risk_single: np.ndarray
    risk_learning: np.ndarray
    fig8_actions: np.ndarray
    fig8_observations: np.ndarray
    fit_truth: np.ndarray
    fit_prior_natural: np.ndarray
    fit_prior_variance: float
    fit_alpha: np.ndarray
    fit_risk: np.ndarray
    fit_eta: np.ndarray
    alpha: float
    beta: float
    eta: float
    omega: float
    tau: float
    erp: float
    zeta: float
    iterations: int
    log_epsilon: float
    precision_step_divisor: float

    @property
    def policies(self) -> np.ndarray:
        return self.policy_controls[:, :, 1]

    def preferences_for(self, risk_seeking: float) -> tuple[np.ndarray, ...]:
        feedback = self.preferences[1].copy()
        feedback[2] = risk_seeking * self.win_basis
        return self.preferences[0], feedback, self.preferences[2]

    def figure8_trial(self, condition: int) -> dict:
        """Return the observed paths in the repository's binary feedback encoding."""
        actions = self.fig8_actions[condition]
        path = self.fig8_observations[condition, :, 1:]
        outcomes = [
            0 if action == 0 else int(path[0 if action == 1 else 1, step]) - 1
            for step, action in enumerate(actions)
        ]
        return {
            "context": int(self.process_context_prior.argmax()),
            "actions": actions.tolist(),
            "outcomes": outcomes,
            "observations": self.fig8_observations[condition].T.tolist(),
        }


@cache
def load_explore_model(path: Path | None = None) -> ExplorationModel:
    model = load_model("explore_exploit", path)
    horizon = _integer(model, "num_timesteps")
    outcomes = ("A_hint", "A_reward", "A_behavior")
    sizes = (3, 3, 4)
    likelihoods = tuple(
        stochastic(model, key, (size, 2, 4)) for key, size in zip(outcomes, sizes, strict=True)
    )
    process_names = _names(model, "process_likelihoods", len(sizes))
    process_likelihoods = tuple(
        stochastic(model, key, (size, 2, 4)) for key, size in zip(process_names, sizes, strict=True)
    )
    process_names = _names(model, "process_transitions", 2)
    process_context, process_behavior = (
        stochastic(model, name, shape)
        for name, shape in zip(process_names, ((2, 2), (4, 4, 4)), strict=True)
    )
    preferences = tuple(
        tensor(model, key, (size, horizon))
        for key, size in zip(("C_hint", "C_reward", "C_behavior"), sizes, strict=True)
    )
    controls = _indices(model, "V_controls", (horizon - 1, 5, 2), upper=4)
    policies = _indices(model, "V", (horizon - 1, 5), upper=4)
    if controls[:, :, 0].any() or not np.array_equal(controls[:, :, 1], policies):
        raise ValueError("The declared explore policies disagree with the full control tensor")
    scenarios = _indices(model, "SimTrials", (5,), upper=100000)
    reversals = _indices(model, "SimReversalAfter", (5,), upper=100000)
    if (reversals >= scenarios).any():
        raise ValueError("Reversal must occur after fewer than all trials")
    fixture_actions = _indices(model, "Fig8Actions", (2, horizon - 1), upper=4)
    fixture_obs = _indices(model, "Fig8Outcomes", (2, 3, horizon), upper=4)
    for actions, observations in zip(fixture_actions, fixture_obs, strict=True):
        if not (policies.T == actions).all(axis=1).any():
            raise ValueError("A Figure 8 path is missing from the declared policy set")
        if not np.array_equal(observations[2, 1:], actions) or (observations[:2] > 2).any():
            raise ValueError("A Figure 8 observation disagrees with its policy or modality")
    counts = _counts(model, "d_context", 2)
    behavior_counts = _counts(model, "d_behavior", 4)
    context_prior = stochastic(model, "D_context", (2,))
    behavior_prior = stochastic(model, "D_behavior", (4,))
    if not (
        np.allclose(context_prior, counts / counts.sum())
        and np.allclose(behavior_prior, behavior_counts / behavior_counts.sum())
    ):
        raise ValueError("The explicit agent priors must normalize their initial concentrations")
    win_basis = tensor(model, "WinBasis", (horizon,))
    risk_single = tensor(model, "RiskSingle", (2,))
    if not np.allclose(preferences[1][2], risk_single[0] * win_basis):
        raise ValueError(
            "The explicit baseline reward preference must match RiskSingle and WinBasis"
        )
    return ExplorationModel(
        likelihoods=likelihoods,
        process_likelihoods=process_likelihoods,
        behavior_transition=stochastic(model, "B_behavior", (4, 4, 4)),
        process_behavior_transition=process_behavior,
        context_transition=stochastic(model, "B_context", (2, 2)),
        process_context_transition=process_context,
        behavior_prior=behavior_prior,
        process_behavior_prior=stochastic(model, _parameter(model, "process_behavior_prior"), (4,)),
        context_prior=context_prior,
        process_context_prior=stochastic(model, "D_process", (2,)),
        process_context_prior_reversed=stochastic(model, "D_process_reversed", (2,)),
        initial_counts=counts,
        initial_behavior_counts=behavior_counts,
        policy_controls=controls,
        habit_prior=stochastic(model, "E", (5,)),
        preferences=preferences,
        win_basis=win_basis,
        horizon=horizon,
        scenarios=MappingProxyType(
            {
                sim: ExplorationScenario(int(trials), int(after))
                for sim, (trials, after) in enumerate(
                    zip(scenarios, reversals, strict=True), start=1
                )
            }
        ),
        risk_single=risk_single,
        risk_learning=tensor(model, "RiskLearning", (2,)),
        fig8_actions=fixture_actions,
        fig8_observations=fixture_obs,
        fit_truth=tensor(model, "FitTruth", (3,)),
        fit_prior_natural=tensor(model, "FitPriorNatural", (3,)),
        fit_prior_variance=_scalar(model, "fit_prior_variance", minimum=np.finfo(float).tiny),
        fit_alpha=tensor(model, "FitAlpha", (3,)),
        fit_risk=tensor(model, "FitRisk", (2,)),
        fit_eta=tensor(model, "FitEta", (2,)),
        alpha=_scalar(model, "alpha", minimum=np.finfo(float).tiny),
        beta=_scalar(model, "beta", minimum=np.finfo(float).tiny),
        eta=_scalar(model, "eta", maximum=1),
        omega=_scalar(model, "omega", minimum=np.finfo(float).tiny, maximum=1),
        tau=_scalar(model, "tau", minimum=1),
        erp=_scalar(model, "erp", minimum=1),
        zeta=_scalar(model, "zeta"),
        iterations=_integer(model, "iterations"),
        log_epsilon=_scalar(model, "log_epsilon", minimum=np.finfo(float).tiny),
        precision_step_divisor=_scalar(model, "precision_step_divisor", minimum=1),
    )


@dataclass(frozen=True)
class AuditoryModels:
    tone_process_likelihood: np.ndarray
    tone_likelihood: np.ndarray
    tone_likelihood_counts: np.ndarray
    tone_transition: np.ndarray
    tone_initial_counts: np.ndarray
    tone_process_prior: np.ndarray
    sequence_process_prior: np.ndarray
    sequence_tone_process: np.ndarray
    sequence_tone_likelihood: np.ndarray
    script_sequence_tone_likelihood: np.ndarray
    script_has_likelihood_counts: bool
    sequence_tone_likelihood_counts: np.ndarray
    sequence_feedback: np.ndarray
    sequence_feedback_counts: np.ndarray
    sequence_transition: np.ndarray
    phase_transition: np.ndarray
    report_transition: np.ndarray
    phase_prior: np.ndarray
    report_prior: np.ndarray
    sequence_initial_counts: np.ndarray
    phase_initial_counts: np.ndarray
    report_initial_counts: np.ndarray
    tone_link: np.ndarray
    policy_controls: np.ndarray
    habit_prior: np.ndarray
    feedback_preference: np.ndarray
    tone_preference: np.ndarray
    schedules: Mapping[str, np.ndarray]
    horizon: int
    eta: float
    omega: float
    alpha: float
    beta: float
    tau: float
    erp: float
    zeta: float
    chi: float
    iterations: int
    log_epsilon: float
    tone_tau: float
    tone_erp: float
    tone_eta: float
    tone_omega: float
    tone_iterations: int
    tone_log_epsilon: float


@cache
def load_auditory_models(
    *, lower_path: Path | None = None, upper_path: Path | None = None
) -> AuditoryModels:
    lower = load_model("auditory_tone", lower_path)
    upper = load_model("auditory_hierarchy", upper_path)
    horizon = _integer(upper, "num_timesteps")
    raw_tone = stochastic(upper, "A_tone", (2, 4, horizon, 3))
    if not np.all(raw_tone == raw_tone[..., :1]):
        raise ValueError("The reported tone must be independent of the report factor")
    sequence_process = raw_tone[..., 0]
    sequence_likelihood, seq_counts = _softened_likelihood(upper, sequence_process)
    lower_process = stochastic(lower, "A", (2, 2))
    lower_likelihood, lower_concentrations = _softened_likelihood(lower, lower_process)
    feedback = stochastic(upper, "A_feedback", (3, 4, horizon, 3))
    feedback_concentrations = _scalar(upper, "likelihood_concentration", minimum=1) * feedback
    feedback_concentrations.flags.writeable = False
    controls = _indices(upper, "V_controls", (horizon - 1, 2, 3), upper=3)
    if controls[:, :, :2].any() or controls[:-1, :, 2].any():
        raise ValueError("Only the report factor is controlled at the final auditory transition")
    preferences = tensor(upper, "C_feedback_time", (3, horizon))
    if not np.array_equal(preferences[:, -1], tensor(upper, "C_feedback", (3,))):
        raise ValueError("The feedback preference summary differs from the last time column")
    process_fields = tuple(
        _parameter(upper, key)
        for key in ("script_upper_concentrations_field", "solver_upper_concentrations_field")
    )
    script_likelihood = (
        sequence_likelihood if process_fields[0] == process_fields[1] else sequence_process
    )
    return AuditoryModels(
        tone_process_likelihood=lower_process,
        tone_likelihood=lower_likelihood,
        tone_likelihood_counts=lower_concentrations,
        tone_process_prior=stochastic(lower, "D", (2,)),
        tone_transition=stochastic(lower, "B", (2, 2)),
        tone_initial_counts=_counts(lower, "d_tone", 2),
        sequence_process_prior=stochastic(upper, "D_sequence", (4,)),
        sequence_tone_process=sequence_process,
        sequence_tone_likelihood=sequence_likelihood,
        script_sequence_tone_likelihood=script_likelihood,
        script_has_likelihood_counts=process_fields[0] == process_fields[1],
        sequence_tone_likelihood_counts=seq_counts,
        sequence_feedback=feedback,
        sequence_feedback_counts=feedback_concentrations,
        sequence_transition=stochastic(upper, "B_sequence", (4, 4)),
        phase_transition=stochastic(upper, "B_phase", (horizon, horizon)),
        report_transition=stochastic(upper, "B_report", (3, 3, 3)),
        phase_prior=stochastic(upper, "D_phase", (horizon,)),
        report_prior=stochastic(upper, "D_report", (3,)),
        sequence_initial_counts=_counts(upper, "d_sequence", 4),
        phase_initial_counts=_counts(upper, "d_phase", horizon),
        report_initial_counts=_counts(upper, "d_report", 3),
        tone_link=stochastic(upper, "ToneLink", (2, 2)),
        policy_controls=controls,
        habit_prior=stochastic(upper, "E", (2,)),
        feedback_preference=preferences,
        tone_preference=tensor(upper, "C_tone", (2, horizon)),
        schedules=MappingProxyType(
            {
                key: _indices(upper, f"Schedule{key.title()}", (10,), upper=4)
                for key in ("standard", "deviant", "control")
            }
        ),
        horizon=horizon,
        eta=_scalar(upper, "eta", maximum=1),
        omega=_scalar(upper, "omega", maximum=1),
        alpha=_scalar(upper, "alpha", minimum=np.finfo(float).tiny),
        beta=_scalar(upper, "beta", minimum=np.finfo(float).tiny),
        tau=_scalar(upper, "tau", minimum=1),
        erp=_scalar(upper, "erp", minimum=1),
        zeta=_scalar(upper, "zeta"),
        chi=_scalar(upper, "chi", maximum=1),
        iterations=_integer(upper, "iterations"),
        log_epsilon=_scalar(upper, "log_epsilon", minimum=np.finfo(float).tiny),
        tone_tau=_scalar(lower, "tau", minimum=1),
        tone_erp=_scalar(lower, "erp", minimum=1),
        tone_eta=_scalar(lower, "eta", maximum=1) if "eta" in (lower.model_parameters or {}) else 1,
        tone_omega=_scalar(lower, "omega", maximum=1)
        if "omega" in (lower.model_parameters or {})
        else 1,
        tone_iterations=_integer(lower, "iterations"),
        tone_log_epsilon=_scalar(lower, "log_epsilon", minimum=np.finfo(float).tiny),
    )


@dataclass(frozen=True)
class PrecisionModel:
    efe: Mapping[str, np.ndarray]
    vfe: np.ndarray
    habit_prior: np.ndarray
    uniform_prior: np.ndarray
    beta: float
    psi: float
    iterations: int


@cache
def load_precision_model(path: Path | None = None) -> PrecisionModel:
    model = load_model("policy_precision", path)
    return PrecisionModel(
        efe=MappingProxyType(
            {label: tensor(model, f"G_{label}", (2,)) for label in ("agreement", "disagreement")}
        ),
        vfe=tensor(model, "F", (2,)),
        habit_prior=stochastic(model, "E_habit", (2,)),
        uniform_prior=stochastic(model, "E", (2,)),
        beta=_scalar(model, "beta", minimum=np.finfo(float).tiny),
        psi=_scalar(model, "psi", minimum=1),
        iterations=_integer(model, "iterations"),
    )
