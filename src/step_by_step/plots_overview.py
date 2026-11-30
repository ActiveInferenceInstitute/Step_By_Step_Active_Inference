"""Cover and chapter graphical abstracts tied to the generated GNN results."""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from .plots_graphical_models import INK, LINE, MUTED, PURPLE, RUST, TEAL, draw_network, panel
from .plots_style import line_axes

CHAPTER_ABSTRACTS = ("abstract-behavior", "abstract-auditory", "abstract-fitting")


def render(results: dict[str, dict]) -> Figure:
    """Use the four source Figure 5 models as the spine of the cover graphic."""
    fig = Figure(figsize=(9.4, 5.1), facecolor="white")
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
        card.text(0.048, 0.185, equation, color=INK, fontsize=9.5)
        card.text(0.048, 0.070, evidence, color=TEAL, fontsize=9.0, fontweight="bold")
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
    fig = Figure(figsize=(9.4, 3.55), facecolor="white")
    fig.text(0.046, 0.923, title, fontsize=18, weight="bold", color=INK)
    fig.text(0.046, 0.843, subtitle, fontsize=10.0, color=MUTED)
    fig.text(
        0.046,
        0.036,
        f"Smith, Friston & Whyte (2022), {source} · GNN computations",
        fontsize=8.6,
        color=MUTED,
    )
    axes = [fig.add_axes((x, 0.230, 0.232, 0.434)) for x in (0.090, 0.409, 0.731)]
    return fig, axes


def _behavior(results):
    fig, (choice, precision, learning) = _chapter(
        "Choices, confidence and learning",
        "Compare the first decision, a change in expected-free-energy precision, and adaptation after a reversal.",
        "Figures 8, 9 and 11",
    )
    for key, label, shift, color in (
        ("explore-averse", "RS = 4", -0.17, TEAL),
        ("explore-seeking", "RS = 8", 0.17, PURPLE),
    ):
        first = results[key]["trace"][0]["action_probabilities"]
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
        results["precision"]["cases"].values(), (TEAL, PURPLE), ("-", "--"), strict=True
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
    learning.axvline(switch - 0.5, color=RUST, lw=1, ls="--", label="Switch")
    learning.plot(trials, [row["p_left_prior"] for row in reversal], color=TEAL, lw=1.5)
    learning.set(ylim=(0, 1.04), yticks=(0, 0.5, 1), xticks=(1, 10, 20, trials[-1]))
    learning.legend(frameon=False, fontsize=8.6, loc="upper right", handlelength=1.5)
    _style(learning, "C · Belief after reversal", xlabel="Trial", ylabel="Prior P(left is better)")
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
        (standard, "Global standard", TEAL, "-"),
        (deviant, "Global deviation", PURPLE, "--"),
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
    report.axvline(4, color=RUST, lw=0.96, ls="--", zorder=0)
    report.set(ylim=(-0.025, 1.045), yticks=(0, 0.5, 1), xticks=range(1, 7))
    _style(report, "A · Report policy", xlabel="Observation epoch", ylabel="P(report ‘different’)")
    report.legend(frameon=False, fontsize=8.4, loc="lower left", handlelength=1.6)
    fig.text(
        0.954, 0.036, "Dashed line marks fourth-tone onset", color=RUST, fontsize=8.2, ha="right"
    )
    for axis, level, left, right, title, color in (
        (tone, 0, deviant, standard, "B · Local tone contrast", TEAL),
        (sequence, 1, standard, deviant, "C · Global sequence contrast", PURPLE),
    ):
        samples = left["phase_samples"][level]
        difference = np.asarray(left["phase_erp"][level]) - right["phase_erp"][level]
        axis.axhline(0, color=LINE, lw=0.85)
        axis.axvline(0, color=RUST, lw=0.96, ls="--")
        axis.plot(samples, difference, color=color, lw=1.6)
        axis.set(xlim=(-4, 38), xticks=(0, 16, 32))
        _style(axis, title, xlabel="Samples from tone onset", ylabel="Standard − deviant (a.u.)")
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
        color=TEAL,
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
    recovery.scatter(truth, fitted, s=24, color=TEAL, edgecolor="white", linewidth=0.4, zorder=3)
    recovery.set(xlim=(0, high), ylim=(0, high), aspect="equal")
    recovery.xaxis.set_major_locator(MaxNLocator(nbins=4))
    recovery.yaxis.set_major_locator(MaxNLocator(nbins=4))
    _style(recovery, "B · Recover action precision", xlabel="Generating α", ylabel="Fitted α")

    bars = models.bar(
        [0, 1], fitting["comparison"]["protected_exceedance"], color=[TEAL, PURPLE], width=0.55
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
    return fig


def render_chapter(chapter: str, results: dict[str, dict]) -> Figure:
    """Summarize the reconstructed results at one of three evidence chapters."""
    return {"behavior": _behavior, "auditory": _auditory, "fitting": _fitting}[chapter](results)
