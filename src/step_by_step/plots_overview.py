"""Cover and chapter graphical abstracts tied to the generated GNN results."""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from .plots_concepts import free_energy_curve
from .plots_graphical_models import ACCENT, DARK, INK, LINE, MUTED, ROSE, draw_network, panel
from .plots_style import line_axes

CHAPTER_ABSTRACTS = (
    "abstract-beliefs",
    "abstract-behavior",
    "abstract-auditory",
    "abstract-fitting",
)


def render(results: dict[str, dict]) -> Figure:
    """Use the four source Figure 5 models as the spine of the cover graphic."""
    fig = Figure(figsize=(9.4, 6.1), facecolor="white")
    fig.text(
        0.043,
        0.943,
        "How a generative model turns evidence into action",
        fontsize=20,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.043,
        0.887,
        "Read down the left column to add time. The models on the right add policies and infer their precision.",
        fontsize=10.8,
        color=MUTED,
    )

    static = results["perception-figure5"]
    first = static["prior"][0]
    updated = static["posterior"][0]
    dynamic = results["hmm"]["summary"][0]
    filtered = dynamic["exact_filter_state_1"]
    smoothed = dynamic["exact_smoother_state_1"]
    hint = results["policy-precision-hint"]["summary"][0]
    hint_prior = hint["policy_prior"][1]
    hint_posterior = hint["policy_posterior"][1]
    values = (
        (
            "A",
            r"$q(s\mid o)=\sigma(\ln D+\ln(A^\top o))$",
            f"State 1 · {first:.2f} prior → {updated:.2f} posterior",
        ),
        (
            "B",
            r"$\pi_0=\sigma(-G)$ for equal habits and unit precision",
            f"Hint-left policy · prior probability {hint_prior:.2f}",
        ),
        (
            "C",
            r"$B_{\tau-1}s_{\tau-1}$ predicts the state at $\tau$",
            f"Initial state 1 · {filtered:.2f} filtered → {smoothed:.2f} smoothed",
        ),
        (
            "D",
            r"$\pi=\sigma(\ln E-F-\gamma G)$ with $\gamma=1/\beta$",
            f"After hint · hint-left posterior {hint_posterior:.2f} and γ = {hint['gamma_after']:.2f}",
        ),
    )
    for i, (stage, equation, evidence) in enumerate(values):
        x = 0.043 + 0.466 * (i % 2)
        y = 0.465 - 0.362 * (i // 2)
        card = fig.add_axes((x, y, 0.448, 0.340))
        panel(card, stage)
        card.text(0.048, 0.185, equation, color=INK, fontsize=10)
        card.text(0.048, 0.070, evidence, color=ACCENT, fontsize=9.0, fontweight="bold")
        graph_y = y + 0.104
        graph_height = 0.160 if stage == "C" else 0.131
        graph = fig.add_axes((x + 0.051, graph_y, 0.355, graph_height))
        draw_network(graph, stage, scale=0.79)

    fig.text(
        0.043,
        0.042,
        "Smith, Friston & Whyte (2022), Figure 5 · GNN calculations",
        fontsize=8.6,
        color=MUTED,
    )
    fig.text(
        0.957,
        0.042,
        "□ Model factor     ● State, outcome or policy quantity",
        ha="right",
        fontsize=8.6,
        color=MUTED,
    )
    return fig


def _style(ax, title, *, xlabel, ylabel):
    ax.set_title(title, fontsize=10.8, fontweight="bold", loc="left", color=INK, pad=8)
    ax.set_xlabel(xlabel, fontsize=9.1, labelpad=4)
    ax.set_ylabel(ylabel, fontsize=9.1, labelpad=4)
    line_axes(ax, size=9.0)


def _chapter(title, subtitle, source):
    fig = Figure(figsize=(9.4, 9.2), facecolor="white")
    fig.text(0.046, 0.949, title, fontsize=18, weight="bold", color=INK)
    fig.text(0.046, 0.910, subtitle, fontsize=10.0, color=MUTED)
    fig.text(
        0.046,
        0.011,
        f"Smith, Friston & Whyte (2022), {source} · GNN computations",
        fontsize=8.6,
        color=MUTED,
    )
    axes = [fig.add_axes((0.112, y, 0.388, 0.153)) for y in (0.675, 0.39, 0.105)]
    return fig, axes


def _readout(fig, row, key, detail):
    """Put a trace-derived statistic beside the quantity it describes."""
    y = (0.790, 0.505, 0.220)[row]
    fig.text(0.565, y, key, color=ACCENT, fontsize=13.5, weight="bold")
    fig.text(0.565, y - 0.026, detail, va="top", linespacing=1.55, color=INK, fontsize=10.6)


def _beliefs(results):
    fig, (update, cost, history) = _chapter(
        "What does the observation change?",
        "A and B use a single cue. C uses a separate two-epoch model and compares two conditioning sets.",
        "Figure 5",
    )
    static = results["perception-figure5"]
    prior = np.asarray(static["prior"])
    posterior = np.asarray(static["posterior"])
    joint = prior * static["likelihood"]
    evidence = joint.sum()
    x = np.arange(2)
    for values, label, shift, color in (
        (prior, "Prior", -0.18, DARK),
        (posterior, "Posterior", 0.18, ACCENT),
    ):
        update.bar(x + shift, values, width=0.34, color=color, label=label)
    update.set(xticks=x, xticklabels=["State 1", "State 2"], ylim=(0, 1.05))
    update.legend(frameon=False, fontsize=9, loc="upper right")
    _style(update, "A · Condition on the cue", xlabel="Hypothesis", ylabel="Probability")
    _readout(
        fig,
        0,
        f"Evidence  {evidence:.3f}",
        f"The two joint masses are {joint[0]:.3f} and {joint[1]:.3f}.\n"
        "Divide the first by their sum to update\n"
        f"the probability of state 1 from {prior[0]:.3f}\n"
        f"to {posterior[0]:.3f}.",
    )
    grid = np.unique(np.r_[np.linspace(0, 1, 201), prior[0], posterior[0]])
    values = free_energy_curve(grid, joint)
    minimum = -np.log(evidence)
    prior_cost, optimum = free_energy_curve([prior[0], posterior[0]], joint)
    cost.plot(grid, values, lw=1.8, color=DARK)
    cost.axhline(minimum, ls=":", color=MUTED)
    cost.scatter([prior[0], posterior[0]], [prior_cost, optimum], color=[DARK, ACCENT], zorder=3)
    _style(cost, "B · Hold the observation fixed", xlabel="Belief q(state 1)", ylabel="F (nats)")
    _readout(
        fig,
        1,
        f"Minimum  {minimum:.3f} nats",
        "The red point is the exact posterior.\n"
        "Keeping the prior instead costs an extra\n"
        f"{prior_cost - minimum:.3f} nats, the KL divergence from\n"
        "the prior to this posterior.",
    )
    rows = results["hmm"]["summary"]
    initial = rows[0]
    filtered = initial["exact_filter_state_1"]
    smoothed = initial["exact_smoother_state_1"]
    epochs = [row["epoch"] for row in rows]
    for key, label, linestyle, marker, color in (
        ("exact_filter_state_1", "Filter", "-", "o", ACCENT),
        ("exact_smoother_state_1", "Smoother", "--", "+", DARK),
    ):
        history.plot(
            epochs,
            [row[key] for row in rows],
            label=label,
            color=color,
            ls=linestyle,
            marker=marker,
            ms=8,
            lw=1.7,
        )
    history.set(xticks=epochs, ylim=(0.86, 1.01))
    history.legend(frameon=False, fontsize=9, loc="lower right")
    _style(history, "C · Use later evidence", xlabel="Represented epoch", ylabel="P(state 1)")
    _readout(
        fig,
        2,
        f"Epoch 1   {filtered:.3f} → {smoothed:.3f}",
        "Filtering uses evidence through the\n"
        "represented epoch. Smoothing also uses\n"
        "later observations. At the final epoch\n"
        "both use the same evidence.",
    )
    return fig


def _behavior(results):
    fig, (choice, precision, learning) = _chapter(
        "Choices, confidence and learning",
        "Compare the first decision, a change in expected-free-energy precision, and adaptation after a reversal.",
        "Figures 8, 9 and 11",
    )
    hint = {}
    for key, label, shift, color in (
        ("explore-averse", "RS = 4", -0.17, ACCENT),
        ("explore-seeking", "RS = 8", 0.17, DARK),
    ):
        first = results[key]["trace"][0]["action_probabilities"]
        hint[key] = first[1]
        choice.bar(np.arange(len(first)) + shift, first, width=0.32, label=label, color=color)
    choice.set(
        ylim=(0, 1.03),
        yticks=(0, 0.5, 1),
        xticks=range(4),
        xticklabels=("Start", "Hint", "Left", "Right"),
    )
    _style(choice, "A · First-action probabilities", xlabel="First control", ylabel="Probability")
    choice.legend(frameon=False, fontsize=8.6, loc="upper right", handlelength=1.3)

    for row, color, linestyle in zip(
        results["precision"]["cases"].values(), (ACCENT, DARK), ("-", "--"), strict=True
    ):
        gamma = row["gamma"]
        label = "Aligns" if gamma[-1] > gamma[0] else "Opposes"
        precision.plot(range(len(gamma)), gamma, color=color, ls=linestyle, lw=1.5, label=label)
    precision.legend(frameon=False, fontsize=8.6, loc="center right", handlelength=1.5)
    precision.set(xticks=(0, 4, 8, 12, 16))
    _style(precision, "B · Policy precision", xlabel="Inference iteration", ylabel="Precision γ")

    reversal = results["reversal"]["summary"]
    trials = [row["trial"] for row in reversal]
    switch = next(
        row["trial"] for row in reversal if row["true_context"] != reversal[0]["true_context"]
    )
    learning.axvline(switch - 0.5, color=ROSE, lw=1, ls="--", label="Switch")
    learning.plot(trials, [row["p_left_prior"] for row in reversal], color=ACCENT, lw=1.5)
    learning.set(ylim=(0, 1.04), yticks=(0, 0.5, 1), xticks=(1, 10, 20, trials[-1]))
    learning.legend(frameon=False, fontsize=8.6, loc="upper right", handlelength=1.5)
    _style(learning, "C · Belief after reversal", xlabel="Trial", ylabel="Prior P(left is better)")
    _readout(
        fig,
        0,
        f"Hint   {hint['explore-averse']:.6f} → {hint['explore-seeking']:.3g}",
        "Raising reward sensitivity (RS) from\n4 to 8 changes the choice distribution.\nThe bars describe prospective actions,\nnot a count of realized choices.",
    )
    cases = results["precision"]["cases"]
    aligned = cases["agreement"]["gamma"][-1]
    opposed = cases["disagreement"]["gamma"][-1]
    _readout(
        fig,
        1,
        f"Final γ   {aligned:.3f}  /  {opposed:.3f}",
        "Agreement with the policy forecast\nraises precision in this example.\nDisagreement lowers it. Compare the\nlast update for the two cases.",
    )
    _readout(
        fig,
        2,
        f"Switch at trial {switch}",
        "The dashed line separates contexts.\nThe agent carries its learned prior into\nthe next trial, so the red curve need\nnot jump at the switch.",
    )
    return fig


def _auditory(results):
    fig, (report, tone, sequence) = _chapter(
        "A fourth tone tests two predictions",
        "Trial 10 tests a local change in tone identity and a global change relative to the learned sequence.",
        "Figures 14–16",
    )
    standard = results["auditory-standard"]["trials"][-1]
    deviant = results["auditory-deviant"]["trials"][-1]
    for trial, label, color, linestyle in (
        (standard, "Global standard", ACCENT, "-"),
        (deviant, "Global deviation", DARK, "--"),
    ):
        frame_probabilities = [frame["policy_posterior"][1] for frame in trial["trace"]]
        report.plot(
            range(1, len(frame_probabilities) + 1),
            frame_probabilities,
            color=color,
            label=label,
            ls=linestyle,
            marker=".",
            lw=1.5,
        )
    report.axvline(4, color=ROSE, lw=0.96, ls="--", zorder=0)
    report.set(ylim=(-0.025, 1.045), yticks=(0, 0.5, 1), xticks=range(1, 7))
    _style(report, "A · Report policy", xlabel="Observation epoch", ylabel="P(report ‘different’)")
    report.legend(frameon=False, fontsize=8.4, loc="lower left", handlelength=1.6)
    _readout(
        fig,
        0,
        "Fourth-tone onset",
        "The vertical line marks the fourth tone.\nThe two schedules share the first nine\ntrials. Compare the probability of\nreporting a change on trial ten.",
    )
    for axis, level, left, right, title, color in (
        (tone, 0, deviant, standard, "B · Local tone contrast", ACCENT),
        (sequence, 1, standard, deviant, "C · Global sequence contrast", DARK),
    ):
        samples = left["phase_samples"][level]
        difference = np.asarray(left["phase_erp"][level]) - right["phase_erp"][level]
        axis.axhline(0, color=LINE, lw=0.85)
        axis.axvline(0, color=ROSE, lw=0.96, ls="--")
        axis.plot(samples, difference, color=color, lw=1.6)
        axis.set(xlim=(-4, 38), xticks=(0, 16, 32))
        _style(axis, title, xlabel="Samples from tone onset", ylabel="Standard − deviant (a.u.)")
    _readout(
        fig,
        1,
        "Local   high − low",
        "A high fourth tone repeats the previous\ntone. The low fourth tone breaks that\nlocal regularity. Zero on the horizontal\naxis marks tone onset.",
    )
    _readout(
        fig,
        2,
        "Global   HHHL − HHHH",
        "The learned sequence ends in a low\ntone. At this level it supplies the\nstandard. The all-high sequence now\nsupplies the deviation.",
    )
    return fig


def _fitting(results):
    fig, (objective, recovery, models) = _chapter(
        "From choices to model evidence",
        "Follow one fit, compare estimates with generating values, and ask whether one model dominates a cohort.",
        "Figure 17 and companion Sim = 5",
    )
    fitting = results["figure17"]
    trajectory = fitting["demonstration"].trajectory
    accepted = [step for step in trajectory if step["accepted"]]
    objective.plot(
        [step["iteration"] + 1 for step in accepted],
        [step["log_evidence"] for step in accepted],
        color=ACCENT,
        lw=1.5,
        marker=".",
    )
    objective.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    _style(objective, "A · Participant fit", xlabel="Iteration", ylabel="Variational log evidence")

    curves = [
        row for row in fitting["recovery"] if row["parameter"] == "alpha" and row["model"] == 2
    ]
    truth = [row["true"] for row in curves]
    fitted = [row["estimate"] for row in curves]
    high = 1.1 * max(*truth, *fitted)
    recovery.plot([0, high], [0, high], color=MUTED, lw=1.0, ls=":")
    recovery.scatter(truth, fitted, s=24, color=ACCENT, edgecolor="white", linewidth=0.4, zorder=3)
    recovery.set(xlim=(0, high), ylim=(0, high), aspect="equal")
    recovery.xaxis.set_major_locator(MaxNLocator(nbins=4))
    recovery.yaxis.set_major_locator(MaxNLocator(nbins=4))
    _style(recovery, "B · Recover action precision", xlabel="Generating α", ylabel="Fitted α")

    bars = models.bar(
        [0, 1], fitting["comparison"]["protected_exceedance"], color=[ACCENT, DARK], width=0.55
    )
    models.bar_label(
        bars,
        fmt="%.3f",
        fontsize=8.5,
        color=INK,
        padding=3,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
    )
    models.axhline(0.5, color=MUTED, ls=":", lw=1)
    models.text(0.5, 0.80, "Dotted line: equal share", ha="center", fontsize=8.1, color=MUTED)
    models.set(
        ylim=(0, 1.11),
        yticks=(0, 0.5, 1),
        xticks=(0, 1),
        xticklabels=("α, RS", "α, RS, η"),
    )
    _style(
        models,
        "C · Group model comparison",
        xlabel="Parameters fitted",
        ylabel="Protected exceedance",
    )
    _readout(
        fig,
        0,
        f"{len(accepted)} accepted steps",
        "Each point is an accepted update for\none simulated participant. The curve\nmeasures fit and complexity together,\nnot accuracy on held-out choices.",
    )
    error = np.sqrt(np.mean(np.square(np.subtract(truth, fitted))))
    _readout(
        fig,
        1,
        f"RMSE   {error:.3f}",
        "The diagonal marks perfect recovery.\nRoot mean square error measures the\ntypical size of a miss in action precision\nfor the two-parameter simulations.",
    )
    _readout(
        fig,
        2,
        "Separate cohorts",
        "The source replay compares evidence\ncolumns from two generating cohorts.\nFor a paired test, fit both models to\nthe same participant histories.",
    )
    return fig


def render_chapter(chapter: str, results: dict[str, dict]) -> Figure:
    """Summarize the reconstructed results at one of four evidence chapters."""
    return {"beliefs": _beliefs, "behavior": _behavior, "auditory": _auditory, "fitting": _fitting}[
        chapter
    ](results)
