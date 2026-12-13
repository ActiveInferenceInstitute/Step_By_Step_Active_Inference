"""Original, source-aligned diagrams of the nested models in Figure 5."""

import itertools

from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from .plots_style import ACCENT, DARK, INK, MUTED, ROSE
from .plots_style import GRID as LINE

STATE = "#f9dfdf"
OUTCOME = "#eeeeee"
POLICY = "#cdcdcd"

PANELS = (
    ("A", "Static perception", "Prior and likelihood explain one observation."),
    (
        "B",
        "Dynamic perception with policy selection",
        "Preferences score policies. Policies specify transitions.",
    ),
    (
        "C",
        "Dynamic perception",
        "Neighboring states contribute to inference across time.",
    ),
    (
        "D",
        "Flexible policy selection",
        "Habit and inferred precision change policy weights.",
    ),
)


def _edge(ax, start, end, scale, *, color=INK, cap=(True, True), arrow=True):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>" if arrow else "-",
            mutation_scale=8.7 * scale,
            shrinkA=6.7 * scale if cap[0] else 0,
            shrinkB=6.7 * scale if cap[1] else 0,
            color=color,
            linewidth=1.06 * scale,
            zorder=1,
        )
    )


def _glyph(ax, position, text, scale, *, fill="white", square=False, color=INK):
    x, y = position
    ax.scatter(
        x,
        y,
        s=(162 if square else 184) * scale**2,
        marker="s" if square else "o",
        facecolor=fill,
        edgecolor=color,
        linewidth=0.93 * scale,
        clip_on=False,
        zorder=2,
    )
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=9.5 * scale,
        color=color,
        zorder=3,
    )


def draw_network(ax, stage, *, scale=1):
    """Draw one stage, with circles for variables/scores and squares for mappings."""
    ax.set(xlim=(0, 100), ylim=(0, 60))
    ax.set_axis_off()
    has_policy = stage in ("B", "D")
    if stage == "A":
        nodes = ((20, 27), (42, 27), (64, 27), (86, 27))
        for start, end in itertools.pairwise(nodes):
            _edge(ax, start, end, scale)
        for position, text, fill in zip(
            nodes,
            ("$D$", "$s$", "$A$", "$o$"),
            ("white", STATE, "white", OUTCOME),
            strict=True,
        ):
            _glyph(ax, position, text, scale, fill=fill, square=fill == "white")
        return

    prior = (8, 27)
    states = [(x, 27) for x in (25, 55, 85)]
    transitions = [(x, 27) for x in (40, 70)]
    chain = [prior, states[0], transitions[0], states[1], transitions[1], states[2]]
    for start, end in itertools.pairwise(chain):
        _edge(ax, start, end, scale)
    _glyph(ax, prior, "$D$", scale, square=True)
    for j, state in enumerate(states, start=1):
        x, _ = state
        likelihood, outcome = (x, 14), (x, 1)
        _edge(ax, state, likelihood, scale)
        _edge(ax, likelihood, outcome, scale)
        _glyph(ax, state, f"$s_{j}$", scale, fill=STATE, color=ACCENT)
        _glyph(ax, likelihood, "$A$", scale, square=True)
        _glyph(ax, outcome, f"$o_{j}$", scale, fill=OUTCOME, color=DARK)
    for j, transition in enumerate(transitions, start=1):
        _glyph(ax, transition, "$B$", scale, square=True)
        color = ROSE if has_policy else MUTED
        ax.text(
            transition[0],
            13,
            rf"$\pi,{j}$" if has_policy else f"${j}$",
            ha="center",
            color=color,
            fontsize=7.0 * scale,
        )

    if has_policy:
        policy = (40, 40)
        controls = [(17, 40), (17, 55)] if stage == "B" else [(17, 47), (10, 59)]
        cost, preference = controls
        _edge(ax, preference, cost, scale, color=ROSE)
        _edge(ax, cost, policy, scale, color=ROSE)
        _edge(ax, policy, transitions[0], scale, color=ROSE)
        join = (70, 40)
        _edge(ax, policy, join, scale, color=ROSE, cap=(True, False), arrow=False)
        _edge(ax, join, transitions[1], scale, color=ROSE, cap=(False, True))
        _glyph(ax, preference, "$C$", scale, square=True, color=ROSE)
        _glyph(ax, cost, "$G$", scale, fill=POLICY, color=ROSE)
        _glyph(ax, policy, r"$\pi$", scale, fill=POLICY, color=ROSE)
        if stage == "D":
            habit, precision, rate = (40, 56), (63, 48), (77, 59)
            for start, end in ((habit, policy), (rate, precision), (precision, policy)):
                _edge(ax, start, end, scale, color=ROSE)
            _glyph(ax, habit, "$E$", scale, square=True, color=ROSE)
            _glyph(ax, rate, r"$\beta$", scale, square=True, color=ROSE)
            _glyph(ax, precision, r"$\tilde\gamma$", scale, fill=POLICY, color=ROSE)


def panel(ax, stage):
    """Draw the shared panel heading and boundary on full-panel coordinates."""
    title, summary = next((entry[1:] for entry in PANELS if entry[0] == stage), (None, None))
    if title is None:
        raise ValueError(f"unknown graphical-model panel {stage!r}")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    ax.add_patch(
        FancyBboxPatch(
            (0.005, 0.005),
            0.990,
            0.990,
            boxstyle="round,pad=0,rounding_size=0.018",
            facecolor="#fcfcfc",
            edgecolor=LINE,
            lw=0.84,
        )
    )
    ax.text(0.035, 0.898, stage, color=ACCENT, fontsize=11.6, fontweight="bold", va="center")
    ax.text(0.099, 0.898, title, color=INK, fontsize=11.0, fontweight="bold", va="center")
    ax.text(0.035, 0.802, summary, color=MUTED, fontsize=8.5, va="center")


def render_networks(result):
    """Reconstruct source Figure 5, with the worked panel driven by native GNN."""
    fig = Figure(figsize=(9.35, 6.38), facecolor="white")
    fig.text(
        0.045,
        0.950,
        "Four generative models for perception and action",
        fontsize=20,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.045,
        0.910,
        "State transitions run horizontally. Observation mappings descend from each state.",
        fontsize=10.7,
        color=MUTED,
    )
    fig.text(
        0.045,
        0.018,
        "Reconstructed from Smith, Friston & Whyte (2022), Figure 5, p. 14.",
        fontsize=8.7,
        color=MUTED,
    )
    fig.text(
        0.955,
        0.018,
        "□ Model factor     ● State, outcome or policy quantity",
        fontsize=8.7,
        color=MUTED,
        ha="right",
    )

    positions = {
        "A": (0.045, 0.473),
        "B": (0.507, 0.473),
        "C": (0.045, 0.059),
        "D": (0.507, 0.059),
    }
    posterior = result["posterior"]
    prior = result["prior"]
    likelihood = result["likelihood_matrix"]
    joint = prior * result["likelihood"]
    observation = result.get("observed_outcome", 0)
    one_hot = tuple(int(category == observation) for category in range(len(likelihood)))

    def pair(values):
        return "(" + ", ".join(f"{value:.2f}" for value in values) + ")"

    for stage, (x, y) in positions.items():
        ax = fig.add_axes((x, y, 0.446, 0.39))
        panel(ax, stage)
        if stage == "A":
            ax.text(
                0.070,
                0.685,
                r"$q(s\mid o)=\sigma(\ln D+\ln(A^\top o))$",
                color=INK,
                fontsize=12.0,
            )
            graph = fig.add_axes((x + 0.075, y + 0.185, 0.297, 0.097))
            draw_network(graph, stage, scale=1.04)
            rows = (
                ("Prior", rf"$D={pair(prior)}$"),
                (
                    "Likelihood rows",
                    rf"$A_1={pair(likelihood[0])},\quad A_2={pair(likelihood[1])}$",
                ),
                (
                    f"Observe category {observation + 1}",
                    rf"$o={one_hot}^\top,\quad D\odot A^\top o={pair(joint)}$",
                ),
                (
                    "Normalize the joint",
                    rf"$q(s\mid o)={pair(posterior)},\quad p(o)={result['evidence']:.2f}$",
                ),
            )
            for j, (label, description) in enumerate(rows):
                row_y = 0.424 - 0.108 * j
                ax.text(0.070, row_y, label, color=MUTED, fontsize=8.9)
                ax.text(0.418, row_y, description, color=ACCENT if j == 3 else INK, fontsize=9.6)
        elif stage == "B":
            graph = fig.add_axes((x + 0.042, y + 0.124, 0.363, 0.151))
            draw_network(graph, stage, scale=0.91)
            ax.text(
                0.056,
                0.232,
                r"$G_\pi=\sum_\tau[\mathrm{KL}(q_{\pi,\tau}(o)\Vert p_{C,\tau})$",
                color=INK,
                fontsize=10.4,
            )
            ax.text(
                0.183,
                0.148,
                r"$+\,\mathrm{E}_{q_{\pi,\tau}(s)}H[p(o_\tau\mid s_\tau)]]$",
                color=INK,
                fontsize=10.4,
            )
            ax.text(
                0.056,
                0.064,
                r"$\pi_0=\sigma(-G)$ for uniform $E$ and fixed $\gamma=1$.",
                color=MUTED,
                fontsize=8.9,
            )
        elif stage == "C":
            graph = fig.add_axes((x + 0.042, y + 0.139, 0.363, 0.259))
            draw_network(graph, stage, scale=0.91)
            ax.text(
                0.056,
                0.265,
                r"$q(s_\tau)=\sigma[\frac{1}{2}(m_{\rm past}+m_{\rm future})+\ln(A^\top o_\tau)]$",
                color=INK,
                fontsize=10.0,
            )
            ax.text(
                0.056,
                0.168,
                r"$m_{\rm past}=\ln D$ initially and $\ln(B_{\tau-1}s_{\tau-1})$ thereafter.",
                color=MUTED,
                fontsize=8.6,
            )
            ax.text(
                0.056,
                0.071,
                r"$m_{\rm future}=\ln(B_\tau^\dagger s_{\tau+1})$ when a future state is represented.",
                color=MUTED,
                fontsize=8.6,
            )
        else:
            graph = fig.add_axes((x + 0.042, y + 0.157, 0.363, 0.122))
            draw_network(graph, stage, scale=0.82)
            rows = (
                r"$F_\pi=\sum_\tau q_{\pi,\tau}^\top[\ln q_{\pi,\tau}-\frac{1}{2}(m_{\rm past}+m_{\rm future})-\ln(A^\top o_\tau)]$",
                r"$\pi_0=\sigma(\ln E-\gamma G),\quad\pi=\sigma(\ln E-F-\gamma G)$",
                r"$\tilde\gamma\sim\mathrm{Gamma}(1,\beta),\quad\gamma=\mathrm{E}[\tilde\gamma]=1/\beta$",
                r"$\beta_{\rm new}=\beta-[\beta-\beta_0+(\pi-\pi_0)^\top(-G)]/\psi$",
            )
            for row_y, equation in zip((0.315, 0.210, 0.136, 0.062), rows, strict=True):
                ax.text(0.056, row_y, equation, color=INK, fontsize=10.1)
    return fig
