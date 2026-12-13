"""Recreate the tutorial's visual encodings from the generated experiment data."""

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle
from matplotlib.ticker import MaxNLocator

from .neural import FREQUENCIES, SAMPLE_HZ, flat_firing_blocks, flat_neural_readouts
from .plots_style import ACCENT, DARK, GRID, INK, MUTED, PROBABILITY, ROSE, figure_title, line_axes

CRIMSON = "#9a0303"
MIDTONE = "#737373"
REPORTS = ["Null", "Same", "Different"]
CONTEXTS = ["Left better", "Right better"]
ACTIONS = ["Start", "Hint", "Left", "Right"]
SEQUENCES = ["HHHH", "LLLL", "HHHL", "LLLH"]


def _figure(heading, rows, cols, *, width=10, height=7, ratios=None):
    fig = Figure(figsize=(width, height), layout="constrained")
    axes = fig.subplots(rows, cols, squeeze=False, gridspec_kw={"height_ratios": ratios})
    figure_title(fig, heading)
    return fig, axes


def _image(ax, values, title, labels=None, *, color=PROBABILITY, limits=(0, 1), ticks=None):
    artist = ax.imshow(
        values, cmap=color, interpolation="nearest", aspect="auto", vmin=limits[0], vmax=limits[1]
    )
    ax.set_title(title, color=INK, fontsize=11, loc="left", fontweight="bold", pad=6)
    ax.set_yticks(range(len(labels)), labels) if labels is not None else ax.set_yticks([])
    if ticks is None:
        ax.set_xticks([])
    else:
        positions, names = ticks
        ax.set_xticks(positions, names)
    ax.tick_params(labelsize=9.1, length=2.5, color=GRID, labelcolor=MUTED)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    return artist


def _lines(
    ax,
    series,
    title,
    colors=(ACCENT, DARK, MIDTONE, ROSE),
    ylabel=None,
    x=None,
    *,
    patterns=("-", "--", "-.", ":"),
):
    array = np.asarray(series)
    if array.ndim == 1:
        array = array[:, None]
    domain = np.arange(len(array)) if x is None else x
    for i, values in enumerate(array.T):
        ax.plot(
            domain,
            values,
            color=colors[i % len(colors)],
            linestyle=patterns[i % len(patterns)],
            linewidth=1.75,
        )
    ax.set_title(title, color=INK, fontsize=11, loc="left", fontweight="bold", pad=6)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color=MUTED)
    line_axes(ax)


def _observed(ax, x, y):
    ax.scatter(
        x, y, marker="o", facecolors="#fff", edgecolors=ROSE, s=27, linewidths=1.35, zorder=4
    )


def _observed_key(label="Observed or chosen"):
    return Line2D(
        [],
        [],
        marker="o",
        markerfacecolor="white",
        markeredgecolor=ROSE,
        lw=0,
        label=label,
    )


def _colorbar(fig, artist, axes, *, label="Probability"):
    bar = fig.colorbar(
        artist,
        ax=axes,
        orientation="horizontal",
        fraction=0.052,
        aspect=45,
        shrink=0.58,
        pad=0.055,
        ticks=[0, 0.5, 1],
    )
    bar.ax.tick_params(labelsize=9, length=2.5, labelcolor=MUTED)
    bar.set_label(label, fontsize=10, color=MUTED)
    bar.outline.set_edgecolor(GRID)


def _probability_key(figure, artist, label, handles):
    color_axis = figure.add_axes((0.36, 0.042, 0.30, 0.013))
    bar = figure.colorbar(artist, cax=color_axis, orientation="horizontal", ticks=(0, 0.5, 1))
    bar.outline.set_edgecolor(GRID)
    bar.ax.tick_params(labelsize=9.5, length=2.5, labelcolor=MUTED, pad=1)
    bar.set_label(label, fontsize=10, color=MUTED, labelpad=2)
    figure.legend(
        handles=handles,
        loc="lower right",
        bbox_to_anchor=(0.983, 0.013),
        frameon=False,
        fontsize=9.0,
        borderaxespad=0,
    )


def _section_heading(figure, slot, label):
    axis = figure.add_subplot(slot)
    axis.set_axis_off()
    axis.text(0.035, 0.50, label, fontsize=13, color=INK, weight="bold", va="center")


def _numbered(positions):
    return list(positions), [str(i + 1) for i in positions]


def _observation_ticks(block_sizes):
    ends = np.cumsum(block_sizes)
    starts = np.r_[0, ends[:-1]]
    return (starts + ends - 1) / 2, [f"t={i}" for i in range(1, len(ends) + 1)]


def _explore_frames(result):
    phase_records = [*result["initial_inference"], *result["trace"]]
    return sorted(phase_records, key=lambda row: (row["trial"], row["observation_epoch"]))


def _firing_timeline(result):
    return np.concatenate(list(flat_firing_blocks(_explore_frames(result))))


def _explore_figure(results):
    """Match the source's state, action, policy, output, and neural plot types."""
    # A portrait page keeps the printed labels near seven points at manuscript width.
    figure = Figure(figsize=(10.0, 11.7))
    figure_title(figure, "Explore–exploit belief, action and response traces")
    grid = figure.add_gridspec(
        4,
        2,
        left=0.085,
        right=0.985,
        bottom=0.122,
        top=0.95,
        height_ratios=(0.045, 1, 0.045, 0.44),
        hspace=0.23,
        wspace=0.24,
    )
    named = (
        ("A · Hint then left", results["explore-averse"]),
        ("B · Direct right", results["explore-seeking"]),
    )
    for col, (label, result) in enumerate(named):
        _section_heading(figure, grid[0, col], f"{label} · RS {result['rs']:g}")
        panel = grid[1, col].subgridspec(
            5, 2, height_ratios=(1, 1.1, 1.42, 1, 1.25), wspace=0.42, hspace=0.74
        )
        trace = result["trace"]
        last = trace[-1]
        chosen = [row["action_index"] for row in trace]
        behavior = [0, *chosen]
        states = last["state_beliefs"]
        context = np.asarray(states["context"])
        choices = np.asarray(states["behavior"])
        epochs = range(len(behavior))
        context_ax = figure.add_subplot(panel[0, 0])
        _image(context_ax, context.T, "Final context", ("Left", "Right"))
        _observed(context_ax, epochs, [last["true_context"]] * len(behavior))
        choice_ax = figure.add_subplot(panel[1, 0])
        _image(
            choice_ax,
            choices.T,
            "Final choice state",
            ACTIONS,
            color=PROBABILITY,
            ticks=_numbered(epochs),
        )
        _observed(choice_ax, epochs, behavior)

        action_ax = figure.add_subplot(panel[:2, 1])
        action = np.asarray([row["action_probabilities"] for row in trace])
        _image(
            action_ax,
            action.T,
            "Action probabilities",
            ACTIONS,
            color=PROBABILITY,
            ticks=_numbered(range(len(trace))),
        )
        _observed(action_ax, range(len(trace)), chosen)

        paths = np.asarray(result["policies"]).T
        paths_ax = figure.add_subplot(panel[2, 0])
        policy_names = [f"π{i + 1}" for i in range(len(paths))]
        _image(
            paths_ax,
            paths,
            "Legal paths",
            policy_names,
            color="Greys_r",
            limits=(0, 4),
            ticks=_numbered(range(paths.shape[1])),
        )
        for policy, sequence in enumerate(paths):
            for time, action_index in enumerate(sequence):
                fg = "white" if action_index < 2 else INK
                paths_ax.text(
                    time,
                    policy,
                    ACTIONS[action_index],
                    ha="center",
                    va="center",
                    fontsize=8.1,
                    color=fg,
                )
        q_ax = figure.add_subplot(panel[2, 1])
        frames = _explore_frames(result)
        policy_blocks = [np.asarray(row["policy_iterations"]) for row in frames]
        tick_positions = _observation_ticks([len(block) for block in policy_blocks])
        _image(
            q_ax,
            np.concatenate(policy_blocks).T,
            "Policy posterior",
            policy_names,
            ticks=tick_positions,
        )
        for boundary in np.cumsum([len(block) for block in policy_blocks])[:-1]:
            q_ax.axvline(boundary - 0.5, lw=0.75, color=GRID, ls="--")

        preferences = result["outcome_preferences"]
        outcomes = [[0], [0], behavior]
        outcomes[0].extend(
            1 + row["outcome_index"] if row["action_index"] == 1 else 0 for row in trace
        )
        outcomes[1].extend(
            1 + row["outcome_index"] if row["action_index"] >= 2 else 0 for row in trace
        )
        modalities = (
            ("Hint", ["Null", "Left", "Right"]),
            ("Feedback", ["Null", "Loss", "Win"]),
            ("Choice", ACTIONS),
        )
        modalities_grid = panel[3:, 0].subgridspec(3, 1, hspace=0.62)
        for i, (title, levels) in enumerate(modalities):
            ax = figure.add_subplot(modalities_grid[i])
            _image(
                ax,
                preferences[i],
                title,
                levels,
                color=PROBABILITY,
                ticks=_numbered(epochs) if i == 2 else None,
            )
            _observed(ax, epochs, outcomes[i])
            if i == 2:
                ax.set_xlabel("Represented epoch τ", fontsize=9, color=MUTED)
        gamma_ax = figure.add_subplot(panel[3:, 1])
        gamma = np.concatenate([row["precision"][1:] for row in frames])
        dopamine = 8 * np.gradient(gamma) + gamma / 8
        _lines(
            gamma_ax,
            np.column_stack((gamma, dopamine)),
            "Precision and proxy",
            colors=(CRIMSON, INK),
        )
        gamma_ax.set_xlabel("Variational iteration", fontsize=9, color=MUTED)

    _section_heading(figure, grid[2, :], "C · Neural readouts for A")
    neural = grid[3, :].subgridspec(2, 3, wspace=0.30, hspace=0.82)
    averse = named[0][1]
    frames = _explore_frames(averse)
    timeline, field, spectrum = flat_neural_readouts(frames)
    times = np.arange(1, len(timeline) + 1) / SAMPLE_HZ
    names = [f"{side}{k}" for k in range(1, 4) for side in ("L", "R")]
    block_ticks = _observation_ticks([len(row["precision"]) - 1 for row in frames])
    context_colors = (ACCENT, DARK)
    epoch_patterns = ("-", "-", "--", "--", ":", ":")
    # Each column pairs one image of the population with its line readout below.
    neural_axes = np.array([[figure.add_subplot(neural[r, c]) for r in range(2)] for c in range(3)])
    firing_image = _image(
        neural_axes[0, 0],
        timeline.T,
        "Context activity",
        names,
        ticks=block_ticks,
    )
    _lines(
        neural_axes[0, 1],
        timeline,
        "Normalized firing",
        colors=context_colors,
        x=times,
        patterns=epoch_patterns,
    )
    neural_axes[0, 1].set_xlabel("Model time (s)", fontsize=8.5, color=MUTED)
    spectrum_ax = neural_axes[1, 0]
    spectrum_ax.pcolormesh(
        times, FREQUENCIES, spectrum, cmap=PROBABILITY.reversed(), shading="auto"
    )
    spectrum_ax.set_title("Spectral magnitude", fontsize=10.5, loc="left", color=INK, weight="bold")
    spectrum_ax.set_ylabel("Hz", fontsize=9)
    spectrum_ax.set_xlabel("Model time (s)", fontsize=8.5, color=MUTED)
    spectrum_ax.tick_params(labelsize=9)
    _lines(
        neural_axes[1, 1],
        field,
        "Field proxy",
        colors=context_colors,
        ylabel="Activity Δ",
        x=times,
        patterns=epoch_patterns,
    )
    neural_axes[1, 1].set_xlabel("Model time (s)", fontsize=8.5, color=MUTED)
    rng = np.random.default_rng(20220204)
    raster = rng.random(timeline.shape) < timeline
    _image(neural_axes[2, 0], raster.T, "Illustrative raster", names, ticks=block_ticks)
    precision = np.concatenate([row["precision"][1:] for row in frames])
    dopamine = 8 * np.gradient(precision) + precision / 8
    _lines(neural_axes[2, 1], dopamine, "Dopamine proxy", colors=(INK,))
    neural_axes[2, 1].set_xlabel("Inference sample", fontsize=9, color=MUTED)
    figure.legend(
        handles=[
            Line2D([], [], color=ACCENT, label="Left better"),
            Line2D([], [], color=DARK, label="Right better"),
            Line2D([], [], color=MUTED, label="τ=1"),
            Line2D([], [], color=MUTED, ls="--", label="τ=2"),
            Line2D([], [], color=MUTED, ls=":", label="τ=3"),
        ],
        title="Context traces in C",
        title_fontsize=9.5,
        loc="lower left",
        bbox_to_anchor=(0.062, 0.006),
        ncols=3,
        columnspacing=0.7,
        frameon=False,
        fontsize=8.8,
    )
    _probability_key(
        figure,
        firing_image,
        "Probability, preference or normalized activity",
        [
            _observed_key("Realized value"),
            Line2D([], [], color=CRIMSON, label="γ (precision)"),
            Line2D([], [], color=INK, ls="--", label="Dopamine proxy"),
        ],
    )
    return figure


def _precision_figure(result):
    fig, axes = _figure(
        "Policy evidence adjusts expected-free-energy precision",
        3,
        2,
        height=6.6,
        ratios=[1.27, 1, 1],
    )
    for col, (name, trace) in enumerate(result["cases"].items()):
        change = (trace["policy_posterior"] - trace["policy_prior"])[0]
        reference = -result["efe"][name]
        ax = axes[0, col]
        for vec, label, color in [(change, "π − π₀", DARK), (reference, "−G", ACCENT)]:
            direction = vec / np.linalg.norm(vec)
            ax.annotate(
                "",
                direction,
                (0, 0),
                arrowprops={"arrowstyle": "-|>", "color": color, "linewidth": 2},
            )
            ax.text(*(direction * 1.18), label, color=color, ha="center", va="center", fontsize=10)
        ax.set(xlim=(-1.5, 1.5), ylim=(-1.32, 1.32), aspect="equal")
        ax.axhline(0, color=GRID, lw=0.8)
        ax.axvline(0, color=GRID, lw=0.8)
        ax.set_axis_off()
        ax.set_title(
            f"{'AB'[col]} · Evidence {name} · initial policy error {trace['g_error'][0]:+.2f}",
            fontsize=11,
            color=INK,
            fontweight="bold",
        )
        gamma = trace["gamma"]
        _lines(
            axes[1, col],
            gamma,
            f"Precision γ · {gamma[0]:.2f} → {gamma[-1]:.2f}",
            ylabel="γ" if col == 0 else None,
        )
        _lines(
            axes[2, col],
            np.r_[0, np.diff(gamma)],
            "Precision change per update",
            ylabel="Δγ" if col == 0 else None,
            colors=(INK,),
        )
        axes[2, col].axhline(0, color=GRID, linewidth=0.8)
        axes[2, col].set_xlabel("Variational iteration", fontsize=9)
        for ax in axes[1:, col]:
            ax.set_xticks([0, 4, 8, 12, 16])
    for row in (1, 2):
        bounds = [ax.get_ylim() for ax in axes[row]]
        for ax in axes[row]:
            ax.set_ylim(min(lo for lo, _ in bounds), max(hi for _, hi in bounds))
    return fig


def _learning_figure(results, prefix):
    is_reversal = prefix == "reversal"
    title = (
        "Reversal learning after a hidden context switch"
        if is_reversal
        else "Learning which machine pays more"
    )
    fig, axes = _figure(title, 6, 2, height=8.6, ratios=[1.3, 0.69, 1.02, 0.85, 0.85, 0.9])
    for col, key in enumerate((f"{prefix}-rs3", prefix)):
        run = results.get(key, results[prefix])
        summary = run["summary"]
        first = run["trace"][::2]
        n_trials = len(first)
        hints = sum(row["action_index"] == 1 for row in first)
        trials = np.arange(1, n_trials + 1)
        axis_ticks = [1, 5, 10, 15, 20, 25, n_trials]
        image = _image(
            axes[0, col],
            np.asarray([row["action_probabilities"] for row in first]).T,
            f"{'AB'[col]} · RS = {run['rs']} · Hint first in {hints}/{n_trials} trials",
            ACTIONS if col == 0 else None,
        )
        _observed(axes[0, col], trials - 1, [row["action_index"] for row in first])
        outcome = [None if row["choice_index"] < 2 else bool(row["win"]) for row in summary]
        for value, color, marker, label in (
            (True, MIDTONE, "o", "Win"),
            (False, ROSE, "x", "Loss"),
            (None, MUTED, "|", "No play"),
        ):
            where = [t for t, observed in zip(trials, outcome, strict=True) if observed is value]
            axes[1, col].scatter(
                where, [0.5] * len(where), color=color, marker=marker, s=24, label=label
            )
        axes[1, col].set(title="Observed outcome", ylim=(0, 1), yticks=[], xticks=[])
        for spine in axes[1, col].spines.values():
            spine.set_color(GRID)
        axes[1, col].title.set(color=INK, size=11, weight="bold", ha="left", x=0)
        _lines(
            axes[2, col],
            np.column_stack(
                (
                    [row["max_surprise"] for row in summary],
                    [min(row["expected_free_energy"]) for row in first],
                )
            ),
            "Surprise and minimum expected free energy",
            ylabel="Nats" if col == 0 else None,
            x=trials,
        )
        _lines(
            axes[3, col],
            [row["gamma_peak"] for row in summary],
            "Peak precision",
            ylabel="γ" if col == 0 else None,
            x=trials,
        )
        firing = _firing_timeline(run)
        firing = firing.reshape(n_trials, -1, firing.shape[1])
        change = np.diff(firing, axis=1, prepend=firing[:, :1, :])
        peak = np.max(np.abs(change), axis=(1, 2))
        _lines(
            axes[4, col],
            peak,
            "Peak field-potential proxy",
            ylabel="|Δ probability|" if col == 0 else None,
            x=trials,
        )
        q = np.asarray([row["p_left_prior"] for row in summary])
        _image(
            axes[5, col],
            np.vstack((q, 1 - q)),
            "Before-trial context belief",
            CONTEXTS if col == 0 else None,
            ticks=(np.asarray(axis_ticks) - 1, axis_ticks),
        )
        axes[5, col].set_xlabel("Trial", fontsize=9)
        for ax in axes[1:5, col]:
            ax.set_xlim(0.5, n_trials + 0.5)
            ax.set_xticks([])
        if col == 0:
            axes[1, col].legend(
                ncols=3, frameon=False, fontsize=7.7, loc="upper right", bbox_to_anchor=(1, 1.15)
            )
            axes[2, col].legend(
                ["Surprise", "Lowest G"], ncols=2, frameon=False, fontsize=7.7, loc="center right"
            )
        if is_reversal:
            switch = next(
                row["trial"] for row in summary if row["true_context"] != summary[0]["true_context"]
            )
            for index, ax in enumerate(axes[:, col]):
                ax.axvline(switch - (1.5 if index in (0, 5) else 0.5), color=ROSE, ls="--", lw=1)
    for i in (2, 3, 4):
        bounds = [ax.get_ylim() for ax in axes[i]]
        for ax in axes[i]:
            ax.set_ylim(min(lo for lo, _ in bounds), max(hi for _, hi in bounds))
    _colorbar(fig, image, axes[5, :])
    events = [_observed_key()]
    if is_reversal:
        events.append(Line2D([], [], color=ROSE, ls="--", label="Context switch"))
    fig.legend(
        handles=events, frameon=False, loc="outside lower right", fontsize=9, ncols=len(events)
    )
    return fig


def _box(ax, x, y, label, *, color=ACCENT, size=10):
    ax.text(
        x,
        y,
        label,
        color=color,
        ha="center",
        va="center",
        fontsize=size,
        bbox={"boxstyle": "round,pad=0.38", "fc": "white", "ec": color, "lw": 1.1},
        zorder=3,
    )


def _arrow(ax, xy, toward, *, color=MUTED, both=False, curve=0):
    patch = FancyArrowPatch(
        xy,
        toward,
        arrowstyle="<->" if both else "->",
        shrinkA=12,
        shrinkB=12,
        mutation_scale=9,
        color=color,
        lw=1.1,
        connectionstyle=f"arc3,rad={curve}",
        zorder=2,
    )
    ax.add_patch(patch)


def _neural_model():
    fig, axes = _figure("Illustrative neural routing for active inference", 1, 2, height=5.85)
    equations = [
        ("Policy beliefs", r"$\pi=\sigma(\ln E-F-\gamma G)$", DARK),
        ("State depolarization", r"$v\leftarrow v+\epsilon$", ACCENT),
        ("State firing", r"$q(s)=\sigma(v)$", ACCENT),
        (
            "State prediction error",
            r"$\epsilon=\ln A^\top o+\frac{1}{2}(\ln Bq_-+\ln B^\dagger q_+)-\ln q$",
            MIDTONE,
        ),
        ("Outcome prediction", r"$q(o)=Aq(s)$", MIDTONE),
        (
            "Expected free-energy components",
            r"$G=\mathrm{risk}+\mathrm{ambiguity}-\mathrm{novelty}$",
            ROSE,
        ),
        (
            "Precision learning",
            r"$G_{\rm err}=(\pi-\pi_0)\cdot(-G)$"
            + "\n"
            + r"$\beta\leftarrow\beta+(\beta_0-\beta-G_{\rm err})/\psi$",
            DARK,
        ),
    ]
    left, right = axes[0]
    left.set(xlim=(0, 1), ylim=(0, 1))
    right.set(xlim=(0, 1), ylim=(0, 1))
    left.axis("off")
    right.axis("off")
    left.set_title("A · Update equations", loc="left", color=INK, weight="bold", fontsize=12)
    right.set_title(
        "B · Candidate population interactions", loc="left", color=INK, weight="bold", fontsize=12
    )
    for y, (label, math, color) in zip(np.linspace(0.89, 0.12, len(equations)), equations):
        left.text(0.02, y + 0.035, label, color=color, fontsize=10, va="center", weight="bold")
        left.text(0.02, y - 0.02, math, color=INK, fontsize=10, va="center")
    coords = {
        "Policy posterior": (0.5, 0.89, DARK),
        "State belief": (0.24, 0.71, ACCENT),
        "Neighboring state": (0.74, 0.71, ACCENT),
        "State error": (0.24, 0.50, MIDTONE),
        "Expected outcome": (0.74, 0.50, MIDTONE),
        "Outcome error": (0.66, 0.28, ROSE),
        "Observations": (0.22, 0.28, ACCENT),
        "Precision γ": (0.22, 0.10, DARK),
        "Policy prediction error": (0.72, 0.10, DARK),
    }
    connections = [
        ("State belief", "Policy posterior"),
        ("Neighboring state", "State error"),
        ("State belief", "State error"),
        ("State error", "State belief"),
        ("State belief", "Expected outcome"),
        ("Observations", "State error"),
        ("Expected outcome", "Outcome error"),
        ("Outcome error", "Policy prediction error"),
        ("Policy posterior", "Policy prediction error"),
        ("Policy prediction error", "Precision γ"),
        ("Precision γ", "Policy posterior"),
    ]
    for first, second in connections:
        _arrow(right, coords[first][:2], coords[second][:2], color=coords[first][2], curve=0.12)
    for label, (x, y, color) in coords.items():
        _box(right, x, y, label, color=color)
    return fig


def _auditory_schema(results):
    fig, axes = _figure("Two-level auditory mismatch", 2, 2, height=6.4, ratios=[1, 0.9])
    left, right = axes[0]
    for ax in (left, right):
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.axis("off")
    for x in (0.17, 0.5, 0.83):
        _box(left, x, 0.82, "Sequence", color=DARK)
        _box(left, x, 0.47, "Tone", color=ACCENT)
        _box(left, x, 0.13, "Sound", color=MIDTONE)
        _arrow(left, (x, 0.82), (x, 0.47), color=DARK, curve=-0.16)
        _arrow(left, (x, 0.47), (x, 0.82), color=ACCENT, curve=-0.16)
        _arrow(left, (x, 0.47), (x, 0.13))
    for a, b in ((0.17, 0.5), (0.5, 0.83)):
        _arrow(left, (a, 0.82), (b, 0.82), color=DARK)
    left.set_title(
        "A · Sequence priors and tone evidence",
        color=INK,
        fontsize=11.3,
        loc="left",
        weight="bold",
    )
    for label, x, y, color in (
        ("Sequence populations", 0.50, 0.83, DARK),
        ("Expected tone", 0.20, 0.50, DARK),
        ("Tone error", 0.81, 0.50, ACCENT),
        ("Tone populations", 0.50, 0.20, MIDTONE),
    ):
        _box(right, x, y, label, color=color)
    for start, end, color in (
        ((0.5, 0.83), (0.2, 0.50), DARK),
        ((0.2, 0.50), (0.5, 0.20), DARK),
        ((0.5, 0.20), (0.81, 0.50), ACCENT),
        ((0.81, 0.50), (0.5, 0.83), ACCENT),
    ):
        _arrow(right, start, end, color=color, curve=0.08)
    right.set_title(
        "B · Slow and fast population updates",
        color=INK,
        fontsize=11.3,
        loc="left",
        weight="bold",
    )
    right.legend(
        handles=[
            Line2D([], [], color=DARK, label="Top-down prior"),
            Line2D([], [], color=ACCENT, label="Bottom-up evidence"),
        ],
        frameon=False,
        fontsize=9,
        ncols=2,
        loc="lower center",
    )
    for i, (title, condition) in enumerate(
        (
            ("C · Local deviation, global standard", "auditory-standard"),
            ("D · Local standard, global deviation", "auditory-deviant"),
        )
    ):
        ax = axes[1, i]
        trials = results[condition]["trials"]
        tones = [[row["tone_index"] for row in trial["trace"][:4]] for trial in trials]
        colors = ["#e7e7e7", DARK]
        _image(ax, tones, title, color=ListedColormap(colors), ticks=_numbered(range(4)))
        ax.set_yticks([0, 8, 9], ["1", "9", "10"])
        ax.set(xlabel="Tone position", ylabel="Trial")
        ax.axhline(8.5, color=ROSE, ls="--", linewidth=1)
        ax.add_patch(Rectangle((2.52, 8.52), 0.96, 0.96, fill=False, edgecolor=ROSE, lw=2))
        if i == 0:
            ax.legend(
                handles=[
                    Patch(facecolor=colors[0], label="High tone"),
                    Patch(facecolor=colors[1], label="Low tone"),
                ],
                frameon=False,
                fontsize=8.5,
                ncols=2,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.15),
            )
    return fig


def _auditory_focus(results):
    return [
        (f"{phase} · trial {trial}", results[condition]["trials"][index])
        for condition, phase in (
            ("auditory-standard", "Global standard"),
            ("auditory-deviant", "Global deviation"),
        )
        for index, trial in ((0, 1), (-1, 10))
    ]


def _auditory_behavior(results):
    """Show the three hidden factors, policy/action distributions and two outcomes."""
    figure = Figure(figsize=(10.4, 11.4))
    figure_title(figure, "Hierarchical auditory beliefs, actions and feedback")
    grid = figure.add_gridspec(
        4,
        2,
        left=0.112,
        right=0.983,
        bottom=0.108,
        top=0.948,
        height_ratios=(0.07, 1, 0.07, 1),
        hspace=0.27,
        wspace=0.27,
    )
    cases = _auditory_focus(results)
    # Compare trial 1 and trial 10 side by side within each global condition.
    model_run = results["auditory-standard"]
    paths = np.asarray(model_run["report_controls"]).T
    tone_preferences, feedback_preferences = model_run["outcome_preferences"]
    for i, (title, trial) in enumerate(cases):
        heading_row = (i // 2) * 2
        _section_heading(figure, grid[heading_row, i % 2], f"{'ABCD'[i]} · {title}")
        panel = grid[heading_row + 1, i % 2].subgridspec(1, 2, wspace=0.50)
        left = panel[0, 0].subgridspec(
            5,
            1,
            height_ratios=(1.32, 1.18, 0.86, 0.68, 1.08),
            hspace=0.56,
        )
        right = panel[0, 1].subgridspec(
            4,
            1,
            height_ratios=(2.2, 0.72, 0.85, 1.3),
            hspace=1.02,
        )
        frames = trial["trace"]
        steps = np.arange(len(frames))
        reports = [row["report"] for row in frames]
        observed_sequence = [row["true_sequence"] for row in frames]
        states = frames[-1]["state_beliefs"]
        posterior_policies = np.asarray([row["policy_posterior"] for row in frames])
        action_dist = np.asarray([row["action_probabilities"] for row in frames[:-1]])

        ax = figure.add_subplot(left[0])
        belief_image = _image(ax, np.asarray(states["sequence"]).T, "Final sequence", SEQUENCES)
        _observed(ax, steps, observed_sequence)
        ax = figure.add_subplot(left[1])
        _image(
            ax,
            np.asarray(states["phase"]).T,
            "Final phase",
            [str(epoch + 1) for epoch in steps],
            color=PROBABILITY,
        )
        ax.set_yticks((0, 2, 5), ("1", "3", "6"))
        _observed(ax, steps, [row["phase"] for row in frames])
        ax = figure.add_subplot(left[2])
        _image(ax, np.asarray(states["report"]).T, "Final report state", REPORTS, color=PROBABILITY)
        _observed(ax, steps, reports)

        ax = figure.add_subplot(right[0])
        _image(
            ax,
            action_dist.T,
            "Actions by decision",
            REPORTS,
            color=PROBABILITY,
            ticks=_numbered(range(len(action_dist))),
        )
        _observed(ax, range(len(action_dist)), reports[1:])
        ax = figure.add_subplot(right[1])
        _image(
            ax,
            paths,
            "Policy controls",
            ["Same", "Different"],
            color=ListedColormap(("#f8f8f8", "#bbbbbb", "#e99c9c")),
            limits=(0, 2),
        )
        for row, column in np.ndindex(paths.shape):
            ax.text(
                column,
                row,
                ("–", "S", "D")[int(paths[row, column])],
                color=INK,
                fontsize=8.1,
                ha="center",
                va="center",
            )
        ax = figure.add_subplot(right[2])
        _image(
            ax,
            posterior_policies.T,
            "Policy posterior",
            ["Same", "Different"],
            color=PROBABILITY,
            ticks=([0, 3, len(frames) - 1], ("t=1", "4", str(len(frames)))),
        )

        ax = figure.add_subplot(left[3])
        _image(ax, tone_preferences, "Tone preference", ["High", "Low"], color=PROBABILITY)
        _observed(ax, steps, [row["upper_tone_outcome"] for row in frames])
        ax = figure.add_subplot(left[4])
        _image(
            ax,
            feedback_preferences,
            "Feedback",
            ["Null", "Wrong", "Correct"],
            color=PROBABILITY,
            ticks=_numbered(steps),
        )
        _observed(ax, steps, [row["feedback"] for row in frames])
        ax.set_xlabel("Represented time τ", fontsize=9, color=MUTED)
        ax = figure.add_subplot(right[3])
        gamma = np.concatenate([row["precision"][1:] for row in frames])
        _lines(
            ax,
            np.column_stack((gamma, trial["dopamine"])),
            "Precision and proxy",
            colors=(CRIMSON, INK),
        )
        ax.set_xlabel("Belief update", fontsize=9, color=MUTED)
    _probability_key(
        figure,
        belief_image,
        "Probability or preference",
        [
            _observed_key("Realized value"),
            Line2D([], [], color=CRIMSON, label="γ (precision)"),
            Line2D([], [], color=INK, ls="--", label="Dopamine proxy"),
        ],
    )
    return figure


def _auditory_responses(results):
    cases = _auditory_focus(results)
    fig = Figure(figsize=(9.6, 9.6))
    figure_title(fig, "Population activity and event-related projections")
    grid = fig.add_gridspec(
        4,
        2,
        left=0.105,
        right=0.985,
        bottom=0.112,
        top=0.942,
        height_ratios=(0.08, 1, 0.08, 1),
        hspace=0.26,
        wspace=0.24,
    )
    projection_spans = {
        field: max(float(np.max(np.abs(trial[field].sum(axis=1)))) for _, trial in cases)
        for field in ("upper_erp", "lower_erp")
    }
    for i, (title, trial) in enumerate(cases):
        heading_row = (i // 2) * 2
        _section_heading(fig, grid[heading_row, i % 2], f"{'ABCD'[i]} · {title}")
        panel = grid[heading_row + 1, i % 2].subgridspec(
            4,
            1,
            height_ratios=(0.94, 1.14, 0.72, 1.14),
            hspace=0.51,
        )
        axes = [fig.add_subplot(row) for row in panel]
        image = _image(
            axes[0],
            trial["upper_firing"].T,
            "Sequence activity",
            SEQUENCES,
            color=PROBABILITY,
        )
        _lines(
            axes[1],
            trial["upper_erp"].sum(axis=1),
            "Sequence projection",
            colors=(DARK,),
        )
        _image(
            axes[2],
            trial["lower_firing"].T,
            "Tone activity",
            ["High", "Low"],
            color=PROBABILITY,
        )
        _lines(
            axes[3],
            trial["lower_erp"].sum(axis=1),
            "Tone projection",
            colors=(ACCENT,),
        )
        length = len(trial["lower_firing"])
        event = length // len(trial["trace"]) * 3
        for index, ax in enumerate(axes):
            ax.set_xlim(-0.5, length - 0.5)
            ax.axvline(event, color=ROSE, lw=1.1, ls="--")
            if index < 3:
                ax.set_xticks([])
        axes[3].set(
            xticks=[0, event, length - 1],
            xticklabels=[-event, 0, length - 1 - event],
        )
        axes[3].set_xlabel("Inference samples from fourth-tone onset", fontsize=9.5, color=MUTED)
        for ax, field in ((axes[1], "upper_erp"), (axes[3], "lower_erp")):
            limit = max(1e-9, projection_spans[field]) * 1.10
            ax.set_ylim(-limit, limit)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3, symmetric=True))
            ax.axhline(0, color=MUTED, lw=0.7, ls=":", zorder=0)
    _probability_key(
        fig,
        image,
        "Normalized firing activity",
        [Line2D([], [], color=ROSE, ls="--", label="Fourth-tone onset")],
    )
    return fig


def _auditory_contrasts(results):
    fig, axes = _figure(
        "Fourth-tone responses and standard-minus-deviation contrasts", 2, 2, height=5.5
    )
    global_standard = results["auditory-standard"]["trials"][-1]
    global_deviant = results["auditory-deviant"]["trials"][-1]
    cases = (
        ("Tone", ("Local standard", "Local deviation"), global_deviant, global_standard),
        ("Sequence", ("Global standard", "Global deviation"), global_standard, global_deviant),
    )
    for row, (level, labels, standard, deviant) in enumerate(cases):
        first = standard["phase_erp"][row]
        second = deviant["phase_erp"][row]
        x = standard["phase_samples"][row]
        difference = first - second
        _lines(
            axes[row, 0],
            np.column_stack((first, second)),
            f"{'AC'[row]} · {level} projected response",
            ylabel="Projected activity",
            x=x,
        )
        axes[row, 0].legend(labels, loc="upper right", fontsize=8.5, frameon=False)
        _lines(
            axes[row, 1],
            difference,
            f"{'BD'[row]} · {level} standard minus deviation",
            colors=(INK,),
            ylabel="Projected activity",
            x=x,
        )
        extrema = [(int(difference.argmin()), "Trough")]
        if row == 1:
            extrema.insert(0, (int(difference.argmax()), "Peak"))
        for index, label in extrema:
            sample = int(x[index])
            unit = "sample" if abs(sample) == 1 else "samples"
            when = "onset" if sample == 0 else f"{sample:+d} {unit}"
            axes[row, 1].scatter([sample], [difference[index]], color=ROSE, s=24, zorder=4)
            axes[row, 1].annotate(
                f"{label} at {when}",
                (sample, difference[index]),
                xytext=((7 if sample < 20 else -7), 9 if difference[index] < 0 else -14),
                ha="left" if sample < 20 else "right",
                textcoords="offset points",
                color=ROSE,
                fontsize=9.2,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2},
            )
        for ax in axes[row]:
            ax.axhline(0, color=GRID, lw=0.85)
            ax.axvline(0, color=ROSE, lw=0.9, ls=":")
            ax.set_xlabel("Samples from fourth-tone onset", fontsize=9.5)
            ax.set_xlim(min(x), max(x))
    return fig


def render(figure: int, results: dict[str, dict]):
    """Return the figure for a named paper exhibit using only supplied run results."""
    if figure == 8:
        return _explore_figure(results)
    if figure == 9:
        return _precision_figure(results["precision"])
    if figure in {10, 11}:
        return _learning_figure(results, "learning" if figure == 10 else "reversal")
    if figure == 12:
        return _neural_model()
    if figure == 13:
        return _auditory_schema(results)
    if figure == 14:
        return _auditory_behavior(results)
    if figure == 15:
        return _auditory_responses(results)
    if figure == 16:
        return _auditory_contrasts(results)
    raise ValueError(f"no simulation plot for Figure {figure}")
