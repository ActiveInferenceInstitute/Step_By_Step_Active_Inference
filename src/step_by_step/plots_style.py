"""Shared typography and contrast for the printed tutorial figures."""

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

INK = "#132a3e"
MUTED = "#43596b"
GRID = "#cbd9df"
TEAL = "#007380"
PURPLE = "#604c92"
RUST = "#a74b30"
PROBABILITY = LinearSegmentedColormap.from_list("gnn_probability", ("#f6fafb", "#adc5d2", INK))


def figure_title(figure: Figure, heading: str, *, size: float = 17.5) -> None:
    """Set one left-aligned title across the concept and quantitative figures."""
    figure.suptitle(heading, x=0.026, ha="left", color=INK, fontsize=size, fontweight="bold")


def line_axes(axis, *, size: float = 9.2) -> None:
    """Keep ticks, text and zero references readable at manuscript width."""
    axis.tick_params(labelsize=size, length=2.6, color=GRID, labelcolor=MUTED, pad=3)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["bottom", "left"]].set_color(GRID)
    axis.xaxis.label.set_color(INK)
    axis.yaxis.label.set_color(INK)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color=GRID, alpha=0.82, linewidth=0.62)
