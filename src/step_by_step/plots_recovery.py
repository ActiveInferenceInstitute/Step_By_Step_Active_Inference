"""Figure 17 recovery and group estimates from the native source-replay profile."""

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from .fitting import Z_95, inversion_prior
from .plots_style import (
    ACCENT,
    DARK,
    GRID,
    INK,
    MUTED,
    PROBABILITY,
    ROSE,
    SIGNED,
    figure_title,
    line_axes,
)

PARAMETERS = ("α", "RS", "η")
COORDINATES = ("log α", "log RS", "logit η")
INTERVAL = Z_95


def _style(ax, title, *, xlabel=None, ylabel=None, grid=True):
    ax.set_title(title, loc="left", color=INK, fontsize=11.5, weight="bold", pad=8)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.xaxis.label.set_size(10.5)
    ax.yaxis.label.set_size(10.5)
    line_axes(ax, size=9.5)
    if not grid:
        ax.grid(False)


def _individual(figure, axes, result):
    path, evidence, deviation, natural, covariance = axes
    fit = result["demonstration"]
    prior, _ = inversion_prior()
    prior = prior[:2]
    truth = np.array([result["known"]["alpha"], result["known"]["rs"]])
    steps = fit.trajectory
    trajectory = np.log([[step["alpha"], step["rs"]] for step in steps]) - prior
    iterations = np.array([step["iteration"] + 1 for step in steps])
    center = fit.position - prior
    accepted = np.array([step["accepted"] for step in steps])
    path.plot(*trajectory[accepted].T, color=GRID, lw=1.4, zorder=1)
    path.scatter(
        *trajectory[accepted].T,
        c=iterations[accepted],
        cmap=PROBABILITY,
        vmin=-len(steps) / 2,
        s=22,
        zorder=2,
    )
    path.scatter(0, 0, color="white", edgecolor=ACCENT, s=30, zorder=3, label="Prior")
    path.scatter(*center, color=ACCENT, marker="D", s=30, zorder=3, label="Fit")
    _style(path, "A   Newton path", xlabel="Δ log α", ylabel="Δ log RS")
    path.legend(frameon=False, fontsize=8, loc="best")

    scores = np.array([step["log_evidence"] for step in steps])
    evidence.plot(iterations[accepted], scores[accepted], ".-", color=ACCENT, lw=1.6)
    if np.any(~accepted):
        rejected = ~accepted
        path.scatter(*trajectory[rejected].T, marker="x", color=ROSE, s=24)
        evidence.scatter(iterations[rejected], scores[rejected], marker="x", color=ROSE)
    evidence.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    _style(evidence, "B   Fit objective", xlabel="Iteration", ylabel="Variational log evidence")

    xy = np.arange(2)
    shift = 0.13
    deviation.axhline(0, color=INK, ls=":", lw=1)
    deviation.errorbar(
        xy - shift,
        center,
        yerr=INTERVAL * np.sqrt(np.diag(fit.covariance)),
        color=ACCENT,
        fmt="o",
        capsize=3,
        lw=1.5,
    )
    deviation.scatter(xy + shift, np.log(truth) - prior, marker="x", color=ROSE, s=30)
    deviation.set_xticks(xy, COORDINATES[:2])
    _style(deviation, "C   Prior-centered fit", ylabel="Δ transformed estimate")

    natural.bar(xy - shift, np.exp(prior), width=0.23, color="#bbbbbb", label="Prior")
    natural.bar(xy + shift, np.exp(fit.position), width=0.23, color=ACCENT, label="Fitted center")
    natural.scatter(xy + shift, truth, marker="x", color=ROSE, s=30, label="Truth", zorder=3)
    natural.set_xticks(xy, PARAMETERS[:2])
    _style(natural, "D   Natural scale")
    natural.legend(frameon=False, fontsize=8, loc="best")

    limit = np.abs(fit.covariance).max()
    color = covariance.imshow(fit.covariance, cmap=SIGNED, vmin=-limit, vmax=limit)
    for row, col in np.ndindex(fit.covariance.shape):
        value = fit.covariance[row, col]
        covariance.text(
            col,
            row,
            f"{value:.3f}",
            ha="center",
            va="center",
            fontsize=11,
            color="white" if abs(value) > 0.65 * limit else INK,
        )
    covariance.set_xticks(xy, COORDINATES[:2])
    covariance.set_yticks(xy, COORDINATES[:2])
    _style(covariance, "E   Fit covariance", grid=False)
    bar = figure.colorbar(color, ax=covariance, shrink=0.72)
    bar.ax.tick_params(labelsize=8, length=2)


def _recovery(axis, rows, parameter, symbol, letter):
    points = [row for row in rows if row["parameter"] == parameter]
    upper = max(max(row["true"], row["estimate"]) for row in points) * 1.08
    axis.plot([0, upper], [0, upper], color=MUTED, ls=":", lw=1.05, label="Exact recovery")
    for count, marker, color in ((2, "o", ACCENT), (3, "^", DARK)):
        selected = [row for row in points if row["model"] == count]
        axis.scatter(
            [row["true"] for row in selected],
            [row["estimate"] for row in selected],
            marker=marker,
            color=color,
            s=24,
            label=f"{count}-parameter fit" if selected else None,
        )
    axis.set(xlim=(0, upper), ylim=(0, upper))
    axis.set_aspect("equal", adjustable="box")
    axis.xaxis.set_major_locator(MaxNLocator(nbins=4))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=4))
    _style(
        axis,
        f"{letter}   Recover {symbol}",
        xlabel=f"Generating {symbol}",
        ylabel=f"Estimated {symbol}",
    )
    if parameter == "alpha":
        axis.legend(frameon=False, fontsize=7.5, loc="upper left")


def _draw_group(axes, group):
    full, averaged = group["full"], group["averaged"]
    full_mean = np.asarray(full["mean"])
    full_sd = np.sqrt(np.diag(full["covariance"])).reshape(full_mean.shape)
    averaged_sd = np.sqrt(averaged["variance"]).reshape(full_mean.shape)
    for effect, (axis, label) in enumerate(
        zip(axes, ("Intercept", "Group contrast", "Centered age"), strict=True)
    ):
        axis.axhline(0, ls=":", lw=0.9, color=INK)
        for item, sd, shift, marker, color, name in (
            (full, full_sd, -0.12, "o", ACCENT, "Full PEB"),
            (averaged, averaged_sd, 0.12, "D", DARK, "Model average"),
        ):
            axis.errorbar(
                np.arange(3) + shift,
                item["mean"][effect],
                yerr=INTERVAL * sd[effect],
                fmt=marker,
                lw=1.4,
                capsize=3,
                markersize=4.6,
                color=color,
                label=name,
            )
        axis.set_xticks(np.arange(3), COORDINATES)
        _style(axis, label, ylabel="Group coefficient" if effect == 0 else None)
    return axes[0].get_legend_handles_labels()


def render_figure17(result):
    """Render Figure 17 from newly simulated, fitted and reduced GNN outputs."""
    figure = Figure(figsize=(10.6, 8.5), facecolor="white")
    figure_title(figure, "Recovering parameters and estimating group effects", size=18)
    # Reserve fixed gutters for the transformed scales, square recovery panels,
    # and covariance colorbar. This keeps PNG and SVG placements reproducible.
    row1 = [
        figure.add_axes((left, 0.707, width, 0.188))
        for left, width in ((0.065, 0.185), (0.325, 0.205), (0.595, 0.18), (0.815, 0.18))
    ]
    row2 = [
        figure.add_axes((left, 0.415, width, 0.215))
        for left, width in ((0.036, 0.23), (0.325, 0.195), (0.552, 0.195), (0.8, 0.195))
    ]
    _individual(figure, [*row1, row2[0]], result)
    for axis, key, symbol, letter in zip(
        row2[1:], ("alpha", "rs", "eta"), PARAMETERS, "FGH", strict=True
    ):
        _recovery(axis, result["recovery"], key, symbol, letter)
    heading = figure.add_axes((0.005, 0.313, 0.99, 0.048))
    heading.set_axis_off()
    heading.text(
        0.02,
        0.4,
        "Group coefficients ± 1.96 SD",
        color=INK,
        weight="bold",
        fontsize=11,
        va="center",
    )
    averaged = result["group"]["averaged"]
    mode = averaged.get("mode", "stable")
    mode_label = {"literal": "Literal SPM", "stable": "Stabilized GNN"}[mode]
    draws = len(averaged["model_indices"])
    heading.text(
        0.98,
        0.4,
        f"{mode_label} · {draws:,} draws",
        color=DARK,
        fontsize=9.2,
        va="center",
        ha="right",
    )
    group_axes = [figure.add_axes((left, 0.032, 0.259, 0.244)) for left in (0.05, 0.392, 0.735)]
    handles, names = _draw_group(group_axes, result["group"])
    heading.legend(handles, names, loc="center", frameon=False, ncols=2, fontsize=8.8)
    return figure
