"""Companion tables, including a crosswalk from MATLAB fields to trace records."""

from .appendix import rain_probabilities


def table_rows(table: str) -> list[dict]:
    if table.startswith("a"):
        return _probabilities(table)
    if table == "01":
        return _rows(("symbol", "meaning", "explore_exploit"), MODEL_VARIABLES)
    if table == "02":
        return _rows(("update", "formalism", "implementation"), UPDATES)
    if table == "03":
        return _rows(("paper_field", "quantity", "companion_trace"), TRACE_FIELDS)
    raise ValueError(f"Unknown table {table}")


def _rows(headers, values):
    return [dict(zip(headers, row, strict=True)) for row in values]


def _probability(value):
    """Drop binary rounding noise so the exported tables print the declared values."""
    return round(float(value), 12)


def _probabilities(table):
    likelihood, joint, posterior = rain_probabilities()
    values = {"a1": likelihood, "a2": joint, "a3": posterior}[table]
    prior = joint.sum(axis=0)  # the declared sky prior D, recovered from the joint
    rows = []
    for index, label in enumerate(("raining", "dry")):
        row = {
            "outcome": label,
            "cloudy": _probability(values[index, 0]),
            "clear": _probability(values[index, 1]),
        }
        if table == "a2":
            row["marginal_outcome"] = _probability(joint[index].sum())
        rows.append(row)
    if table in {"a1", "a2"}:
        rows.append(
            {
                "outcome": "prior sky",
                "cloudy": _probability(prior[0]),
                "clear": _probability(prior[1]),
                **({"marginal_outcome": 1.0} if table == "a2" else {}),
            }
        )
    return rows


MODEL_VARIABLES = (
    ("o_tau", "observed outcomes", "hint, reward, and displayed choice modalities"),
    ("s_tau", "hidden states", "better-machine context and choice location factors"),
    ("pi", "allowed sequences of actions", "stay, hint-left, hint-right, left-stay, right-stay"),
    ("A", "likelihood of each observation conditional on states", "hint, reward, choice tensors"),
    (
        "B",
        "transition conditional on the current state and action",
        "fixed context and controlled choice",
    ),
    ("C", "outcome preferences across time", "win preference varies by decision time"),
    ("D", "prior over initial states", "uncertain context and known start location"),
    ("E", "habitual prior weights for policies", "uniform in the baseline case"),
)

UPDATES = (
    (
        "infer initial state",
        "softmax((log D + log backward)/2 + log likelihood)",
        "HMM, Appendix B",
    ),
    (
        "infer intermediate state",
        "softmax((log forward + log backward)/2 + log likelihood)",
        "HMM marginal message passing",
    ),
    ("infer terminal state", "softmax(log forward/2 + log likelihood)", "HMM, Appendix B"),
    (
        "evaluate expected free energy G",
        "risk + ambiguity, or preference cost minus information gain",
        "explore–exploit, novelty demonstration",
    ),
    (
        "evaluate marginal free energy F",
        "expected log belief minus expected log joint, with marginal transition terms",
        "HMM and policy evidence",
    ),
    ("infer policies", "softmax(log E - F - gamma * G)", "explore–exploit and precision"),
    (
        "infer an action",
        "marginalize policies by current action and apply action precision",
        "simulation and replay",
    ),
    (
        "update precision",
        "beta -= (beta - beta0 + dot(q_pi - prior_pi, -G))/psi; gamma = 1/beta",
        "precision",
    ),
)

TRACE_FIELDS = (
    ("MDP.F", "negative VFE by time and policy", "policy VFE uses the positive cost convention"),
    ("MDP.G", "negative EFE by time and policy", "policy EFE uses the positive cost convention"),
    (
        "MDP.H",
        "total negative VFE",
        "combine per-policy F using policy weights and policy complexity",
    ),
    (
        "MDP.Fa/Fb/Fd",
        "Dirichlet parameter free energy",
        "Dirichlet updates and before/after concentrations",
    ),
    (
        "MDP.O",
        "observed modality vectors",
        "hint, reward and choice outcome labels or encoded indices",
    ),
    ("MDP.P", "action probabilities", "marginalized action distribution"),
    (
        "MDP.Q",
        "states conditional on policy",
        "belief about each represented time and policy where modeled",
    ),
    ("MDP.R", "policy posterior", "inferred policy after each observed outcome"),
    ("MDP.X", "policy-averaged state posterior", "observation-conditioned state posterior"),
    ("MDP.un", "iterative policy activity", "policy posterior on each precision update"),
    ("MDP.vn", "state prediction-error proxy", "error on each state-update iteration"),
    ("MDP.xn", "normalized firing proxy", "state beliefs split by update and represented time"),
    ("MDP.wn", "tonic precision proxy", "gamma at each precision iteration"),
    ("MDP.dn", "phasic precision proxy", "change in gamma between iterations"),
    (
        "MDP.rt",
        "elapsed solver time",
        "iteration index offers a deterministic view of update duration",
    ),
)
