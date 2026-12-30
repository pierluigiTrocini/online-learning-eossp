"""Figure of an experiment: mean cumulated pseudo-regret (A21) per learner."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from eosol.online.regret import REFERENCE_LABEL, cumulative, mean_and_stderr
from eosol.online.runner import Results

#: One colour per learner, whatever else is drawn (categorical palette checked for colour blindness).
COLORS = dict(thompson="#257de0", ucb="#f47230", priority_quality="#00b894", priority="#f2a600", random="#ee7fac")
LABELS = dict(thompson="Thompson Sampling", ucb="UCB", priority_quality="priority and angle (wₚ)", priority="priority (ρₚ)", random="random")
LEARNING = ("thompson", "ucb")
_INK, _MUTED, _GRID = "#191919", "#666666", "#e6e6e6"


def _panel(ax, res: Results, names: list[str], title: str) -> None:
    ends = []
    for name in names:
        x = cumulative(res.rows, name, "pseudo_regret")
        mean, err = mean_and_stderr(x)
        t = np.arange(1, len(mean) + 1)
        if err is not None:
            ax.fill_between(t, mean - err, mean + err, color=COLORS[name], alpha=0.2, linewidth=0)
        ax.plot(t, mean, color=COLORS[name], linewidth=2, solid_capstyle="round", solid_joinstyle="round", label=LABELS[name])
        ends.append(float(mean[-1]))
    ax.axhline(0, color=_MUTED, linewidth=1.5, dashes=(6, 4), linestyle="--", zorder=1.5, label=f"π* ({REFERENCE_LABEL}) = 0")
    ax.margins(x=0)
    lo, hi = ax.get_ylim()
    last = -np.inf
    for y in sorted(ends):  # value at the end of each line, unless it would collide
        if y - last > 0.055 * (hi - lo):
            ax.annotate(f"{y:.3g}", (len(mean), y), xytext=(5, 0), textcoords="offset points", va="center", color=_INK, fontsize=9)
            last = y
    ax.set_title(title, loc="left", color=_INK, fontsize=11)
    ax.set_xlabel("round t", color=_MUTED)
    ax.set_ylabel("cumulated pseudo-regret (A21)", color=_MUTED)
    ax.grid(axis="y", color=_GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(colors=_MUTED, length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, fontsize=9, labelcolor=_INK, loc="upper left")


def plot_regret(res: Results, path: str | Path) -> None:
    """Two panels: every learner, and only those that learn (otherwise the references set the scale)."""
    learning = [n for n in res.config.learners if n in LEARNING]
    panels = [("All learners", list(res.config.learners))]
    if learning and len(learning) < len(res.config.learners):
        panels.append(("Learning algorithms only (different scale)", learning))
    fig = Figure(figsize=(6.4 * len(panels), 4.9), facecolor="white", layout="constrained")
    FigureCanvasAgg(fig)
    for ax, (title, names) in zip(np.atleast_1d(fig.subplots(1, len(panels))), panels):
        _panel(ax, res, names, title)
    n = len(res.seeds)
    band = "band: ± 1 standard error" if n > 1 else "one seed: no band"
    fig.suptitle(f"{res.config.name}: mean over {n} seed{'s' * (n > 1)}, {band}", x=0.01, ha="left", color=_INK, fontsize=12)
    fig.supxlabel("π* is myopic and uses the greedy oracle: it is not an upper bound, the regret may be negative. This is not an α-regret (A24).", x=0.01, ha="left", color=_MUTED, fontsize=8.5)
    fig.savefig(path, dpi=150)
