"""Original concept illustrations and independently computed analytic panels."""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from scipy.special import xlogy

from .plots_graphical_models import render_networks
from .plots_style import ACCENT, DARK, INK, MUTED, figure_title, line_axes
from .plots_style import ROSE as RED

WASH = "#f6f6f6"


def _figure(heading: str, size: tuple[float, float] = (9.5, 3.9)) -> Figure:
    fig = Figure(figsize=size, layout="constrained")
    figure_title(fig, heading)
    return fig


def _diagram(ax):
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    return ax


def _box(ax, x, y, label, *, width=0.23, height=0.14, color=ACCENT):
    patch = FancyBboxPatch(
        (x - width / 2, y - height / 2),
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.025",
        linewidth=1.25,
        edgecolor=color,
        facecolor=WASH,
        zorder=3,
    )
    ax.add_patch(patch)
    ax.text(x, y, label, ha="center", va="center", color=INK, fontsize=11, zorder=4)


def _arrow(ax, start, end, *, label="", color=INK, rad=0.0, dashed=False, pad=4):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=10,
            linewidth=1.35,
            color=color,
            connectionstyle=f"arc3,rad={rad}",
            linestyle="--" if dashed else "-",
            shrinkA=pad,
            shrinkB=pad,
            zorder=2,
        )
    )
    if label:
        x, y = (np.asarray(start) + np.asarray(end)) / 2
        ax.text(x, y + 0.05, label, ha="center", color=color, fontsize=10.4)


def _column_bars(ax, arrays, labels):
    positions = np.arange(2)
    for index, (values, label) in enumerate(zip(arrays, labels, strict=True)):
        bars = ax.bar(
            positions + (index - 1) * 0.24,
            values,
            width=0.21,
            color=("#eaeaea", "#afafaf", ACCENT)[index],
            edgecolor=INK,
            linewidth=0.6,
            hatch=("", "//", "")[index],
            label=label,
        )
        ax.bar_label(bars, fmt="%.2f", fontsize=9.6, padding=3)
    ax.set(
        ylim=(0, 1.08), ylabel="Probability", xticks=positions, xticklabels=("Concave", "Convex")
    )
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.legend(frameon=False, ncols=3, fontsize=9.7, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    line_axes(ax)


def _perception(result: dict) -> Figure:
    fig = _figure("Perception combines prior beliefs with sensory evidence")
    drawing, chart = fig.subplots(1, 2, gridspec_kw={"width_ratios": (0.8, 1.2)})
    field = np.linspace(-1, 1, 240)
    x, y = np.meshgrid(field, field)
    radius = np.sqrt(x**2 + y**2)
    shading = np.clip(0.50 - 0.48 * y + 0.21 * radius**3, 0.04, 0.96)
    drawing.imshow(
        np.ma.masked_where(radius > 0.93, shading),
        cmap="gray",
        extent=(-1, 1, -1, 1),
        origin="lower",
        vmin=0,
        vmax=1,
    )
    drawing.set_title(
        "A · One cue, two possible shapes", fontsize=12, color=INK, loc="left", weight="bold"
    )
    drawing.axis("off")
    prior = np.asarray(result["prior"])
    likelihood = np.asarray(result["likelihood"])
    posterior = np.asarray(result["posterior"])
    _column_bars(
        chart, (prior, likelihood, posterior), ("p(shape)", "p(cue | shape)", "p(shape | cue)")
    )
    chart.set_title("B · Beliefs before and after the cue", loc="left", weight="bold", color=INK)
    chart.text(
        0.02,
        0.97,
        f"Cue evidence p(o) = {float(result['evidence']):.2f}",
        transform=chart.transAxes,
        va="top",
        fontsize=9.6,
        color=MUTED,
    )
    chart.set_ylim(0, 1.19)
    return fig


def _cycle() -> Figure:
    fig = _figure("The perception–action cycle")
    ax = _diagram(fig.subplots())
    ax.add_patch(Rectangle((0.05, 0.16), 0.39, 0.69, color="#eeeeee", zorder=0))
    ax.add_patch(Rectangle((0.56, 0.16), 0.39, 0.69, color="#fff2f2", zorder=0))
    ax.text(
        0.245, 0.79, "Generative process", ha="center", color=INK, fontsize=13, fontweight="bold"
    )
    ax.text(0.755, 0.79, "Generative model", ha="center", color=INK, fontsize=13, fontweight="bold")
    _box(ax, 0.245, 0.54, r"World state generates $o_t$", width=0.31)
    _box(ax, 0.755, 0.54, r"Infer hidden causes of $o_t$", width=0.31)
    _box(ax, 0.755, 0.28, r"Evaluate policies and choose $a_t$", width=0.31)
    _box(ax, 0.245, 0.28, r"$a_t$ helps determine the next state", width=0.31)
    _arrow(ax, (0.4, 0.54), (0.60, 0.54), label=r"Observation $o_t$", color=ACCENT)
    _arrow(ax, (0.60, 0.28), (0.4, 0.28), label=r"Action $a_t$", color=DARK)
    _arrow(ax, (0.755, 0.46), (0.755, 0.36))
    _arrow(ax, (0.245, 0.36), (0.245, 0.46))
    return fig


def free_energy_curve(grid, joint=(0.4, 0.1)):
    """Figure 3's binary case, evaluated directly from its joint probabilities."""
    q = np.column_stack((grid, 1 - np.asarray(grid)))
    return np.sum(xlogy(q, q) - xlogy(q, np.asarray(joint)), axis=1)


def _variational(result: dict) -> Figure:
    fig = _figure("Exact Bayes and the variational free-energy objective")
    bayes, opt = fig.subplots(1, 2, gridspec_kw={"width_ratios": (0.8, 1.2)})
    _diagram(bayes)
    bayes.set_title("A · Normalize the joint", color=INK, loc="left", weight="bold", fontsize=12)
    opt.set_title(
        "B · Score beliefs for the same observation",
        color=INK,
        loc="left",
        weight="bold",
        fontsize=12,
    )
    prior = np.asarray(result["prior"])
    likelihood = np.asarray(result["likelihood"])
    joint = prior * likelihood
    evidence = float(joint.sum())
    posterior = joint / evidence
    for y, title, expression in (
        (
            0.77,
            "Joint probabilities",
            rf"$[{prior[0]:.2f} \cdot {likelihood[0]:.2f},\ {prior[1]:.2f} \cdot {likelihood[1]:.2f}]$",
        ),
        (0.51, "Evidence", rf"${joint[0]:.2f} + {joint[1]:.2f} = {evidence:.2f}$"),
        (0.25, "Exact posterior", rf"$[{posterior[0]:.2f},\ {posterior[1]:.2f}]$"),
    ):
        _box(bayes, 0.5, y, f"{title}\n{expression}", width=0.70, height=0.18)
    for top, bottom in [(0.66, 0.62), (0.40, 0.36)]:
        _arrow(bayes, (0.5, top), (0.5, bottom), pad=1)
    dense = np.linspace(0.001, 0.999, 400)
    steps = np.array([0.5, 0.6, 0.7, 0.8, 0.9])
    opt.plot(dense, free_energy_curve(dense, joint), color=INK, linewidth=2)
    opt.scatter(steps, free_energy_curve(steps, joint), c=[ACCENT] * 4 + [RED], zorder=4)
    opt.axvline(posterior[0], color=ACCENT, linestyle="--", linewidth=1)
    opt.annotate(
        rf"$q(s_1)={posterior[0]:.2f}$ minimizes $F$",
        (posterior[0], -np.log(evidence)),
        xytext=(0.42, 1.14),
        arrowprops={"arrowstyle": "->", "color": ACCENT},
        fontsize=10,
    )
    opt.axhline(-np.log(evidence), color=MUTED, linestyle=":", linewidth=1)
    opt.text(
        0.025,
        -np.log(evidence) + 0.035,
        rf"$-\ln p(o)={-np.log(evidence):.3f}$",
        color=MUTED,
        fontsize=9.2,
    )
    opt.annotate(
        "Start",
        (steps[0], free_energy_curve(steps, joint)[0]),
        xytext=(-19, 12),
        textcoords="offset points",
        fontsize=9,
        color=ACCENT,
    )
    opt.annotate(
        "Past the minimum",
        (steps[-1], free_energy_curve(steps, joint)[-1]),
        xytext=(-17, 22),
        textcoords="offset points",
        fontsize=9,
        color=RED,
    )
    opt.set(xlabel=r"Approximate posterior  $q(s_1)$", ylabel="Variational free energy (nats)")
    line_axes(opt)
    return fig


def _task(result: dict) -> Figure:
    fig = _figure("Five policies over two decisions", (9.5, 4.45))
    ax = _diagram(fig.subplots())
    names = ("Start", "Ask for a hint", "Choose left", "Choose right")
    policies = np.asarray(result["policies"]).T
    for i, ((first, second), y) in enumerate(
        zip(policies, np.linspace(0.77, 0.16, len(policies)), strict=True), 1
    ):
        hue = (INK, ACCENT, DARK, DARK)[first]
        first_label = "Stay at start" if first == 0 else names[first]
        second_label = (
            names[second] if second else "Stay at start" if first == 0 else "Return to start"
        )
        ax.text(
            0.079, y, rf"$\pi_{i}$", color=hue, fontsize=13, weight="bold", va="center", ha="center"
        )
        _box(ax, 0.37, y, first_label, width=0.34, height=0.103, color=hue)
        _box(ax, 0.78, y, second_label, width=0.30, height=0.103, color=hue)
        _arrow(ax, (0.55, y), (0.62, y), color=hue, pad=1.0)
    for x, label in ((0.079, "Policy"), (0.37, "First decision"), (0.78, "Second decision")):
        ax.text(x, 0.92, label, ha="center", color=INK, fontsize=11.3, weight="bold")
    ax.text(
        0.50,
        0.025,
        "Hint paths use both decisions. A direct machine choice leaves only a return to start.",
        ha="center",
        color=MUTED,
        fontsize=10.4,
    )
    return fig


def _factors(policy: bool) -> Figure:
    title = (
        "Past evidence and future outcomes weight policies"
        if policy
        else "Messages into a hidden state"
    )
    fig = _figure(title, (9.5, 4.6))
    ax = _diagram(fig.subplots())
    if policy:
        ax.text(
            0.5, 0.89, r"$q(\pi)=\sigma(\ln E-F-\gamma G)$", ha="center", fontsize=15, color=DARK
        )
    else:
        ax.text(0.08, 0.91, "VMP", fontsize=11, fontweight="bold", color=DARK)
        ax.text(
            0.15,
            0.91,
            r"$q(s_\tau\mid\pi)\propto\exp\left(\mathrm{E}_{q_{-\tau}}[\ln p(o_{1:T},s_{1:T}\mid\pi)]\right)$",
            fontsize=13,
            color=DARK,
        )
        ax.text(0.08, 0.79, "MMP", fontsize=11, fontweight="bold", color=ACCENT)
        ax.text(
            0.15,
            0.79,
            r"$q(s_\tau\mid\pi)\propto\exp\left(\frac{1}{2}m_{\rm past}+m_{\rm obs}+\frac{1}{2}m_{\rm future}\right)$",
            fontsize=13,
            color=ACCENT,
        )
    factors = ((0.095, "$D$"), (0.355, r"$B_{\pi,1}$"), (0.635, r"$B_{\pi,2}$"))
    states = (0.225, 0.495, 0.775)
    for x, label in factors:
        _box(ax, x, 0.43, label, width=0.113, height=0.114)
    for index, x in enumerate(states, 1):
        ax.scatter(x, 0.43, s=32, color=INK, zorder=4)
        _box(ax, x, 0.20, "$A$", width=0.11, height=0.105)
        ax.plot([x, x], [0.27, 0.43], color=INK, lw=1.1, zorder=1)
        ax.plot([x, x], [0.12, 0.07], color=INK, lw=1.1, zorder=1)
        ax.text(x, 0.474, rf"$s_{index}$", ha="center", fontsize=10)
        ax.text(x, 0.012, rf"$o_{index}$", ha="center", fontsize=10)
    for left, right in (
        (0.095, 0.225),
        (0.225, 0.355),
        (0.355, 0.495),
        (0.495, 0.635),
        (0.635, 0.775),
    ):
        ax.plot([left, right], [0.43, 0.43], color=INK, lw=1.1, zorder=1)
    if policy:
        _box(ax, 0.495, 0.65, r"Policy posterior $q(\pi)$", width=0.245, height=0.088, color=DARK)
        ax.text(0.495, 0.798, r"Habit $\ln E$", color=DARK, ha="center", fontsize=10.4)
        _arrow(ax, (0.495, 0.77), (0.495, 0.705), color=DARK, pad=1)
        ax.axvline(0.560, ymin=0.08, ymax=0.56, color=RED, linestyle="--", linewidth=1.15, zorder=0)
        ax.text(0.19, 0.70, r"Observation score $-F$", color=ACCENT, ha="center", fontsize=10.8)
        ax.text(
            0.80, 0.70, r"Prospective score $-\gamma G$", color=DARK, ha="center", fontsize=10.8
        )
        _arrow(ax, (0.25, 0.645), (0.365, 0.645), color=ACCENT, pad=1)
        _arrow(ax, (0.75, 0.645), (0.625, 0.645), color=DARK, pad=1)
    else:
        ax.text(
            0.50,
            0.65,
            r"Incoming messages for $s_2$",
            ha="center",
            color=INK,
            fontsize=11,
            fontweight="bold",
        )
        for start, end, color in (
            ((0.417, 0.46), (0.478, 0.46), ACCENT),
            ((0.575, 0.46), (0.515, 0.46), DARK),
            ((0.495, 0.275), (0.495, 0.415), RED),
        ):
            _arrow(ax, start, end, color=color, pad=1)
        ax.text(0.398, 0.56, "Past transition", color=ACCENT, ha="center", fontsize=10)
        ax.text(0.589, 0.56, "Future transition", color=DARK, ha="center", fontsize=10)
        ax.text(0.528, 0.30, "Observation", color=RED, ha="left", fontsize=10)
    return fig


def _venn() -> Figure:
    fig = _figure("Conditional probability changes the denominator", (9.5, 4.2))
    for index, ax in enumerate(fig.subplots(1, 2)):
        _diagram(ax)
        ax.set_aspect("equal")
        ax.add_patch(Rectangle((0.02, 0.15), 0.96, 0.70, fill=False, edgecolor="#999999"))
        a = Circle((0.42, 0.50), 0.27, facecolor=WASH, edgecolor=INK, linewidth=1.5)
        b = Circle((0.63, 0.50), 0.24, fill=False, edgecolor=INK, linewidth=1.3, linestyle="--")
        overlap = Circle((0.63, 0.50), 0.24, color=ACCENT, alpha=0.75)
        ax.add_patch(a)
        ax.add_patch(overlap)
        overlap.set_clip_path(a)
        if index == 0:
            ax.add_patch(b)
            ax.text(0.77, 0.50, "$B$", fontsize=13, va="center")
            ax.set_title(
                r"A · Full sample space: $P(A\cap B)$",
                color=INK,
                fontsize=12.2,
                loc="left",
                weight="bold",
            )
        else:
            ax.text(0.54, 0.50, r"$A\cap B$", color="white", fontsize=12, ha="center", va="center")
            ax.set_title(
                r"B · Within A: $P(B\mid A)=P(A\cap B)/P(A)$",
                color=INK,
                fontsize=12.2,
                loc="left",
                weight="bold",
            )
        ax.text(0.25, 0.50, "$A$", fontsize=14, va="center")
        ax.text(
            0.50,
            0.08,
            ("Reference set: all cases", "Reference set: cloudy cases (A)")[index],
            fontsize=10.2,
            color=MUTED,
            ha="center",
        )
    return fig


def render(figure: int | str, results: dict[str, dict]) -> Figure:
    """Return a diagram, or a plot with computed rather than traced data."""
    figures = {
        1: lambda: _perception(results["perception"]),
        2: _cycle,
        3: lambda: _variational(results["perception-figure3"]),
        4: lambda: _task(results["explore-seeking"]),
        5: lambda: render_networks(results["perception-figure5"]),
        6: lambda: _factors(False),
        7: lambda: _factors(True),
        "a1": _venn,
    }
    return figures[figure]()
