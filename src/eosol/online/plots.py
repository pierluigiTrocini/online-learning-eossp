"""Figures of an experiment: mean cumulated regret per learner, along the trajectory and per round."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from eosol.online.regret import cumulative, mean_and_stderr, reference_label
from eosol.online.runner import Results

#: Colours by position in the config (categorical palette checked for colour blindness); after the
#: last one they start again with a dashed line.
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")
LEARNING = ("thompson", "ucb")
_INK, _MUTED, _GRID = "#191919", "#666666", "#e6e6e6"


#: Column of ``rounds.csv`` -> title of the panel.
PANELS = dict(
    pseudo_regret="Trajectory regret (A21): π* follows its own history",
    per_round_regret="Per-round regret: π* on the problem of the learner",
)


def _panel(ax, res: Results, names: list[str], column: str) -> None:
    position = {x.label: n for n, x in enumerate(res.config.learners)}
    ax.axhline(0, color=_MUTED, linewidth=1.5, dashes=(6, 4), linestyle="--", zorder=1.5, label=f"π* ({reference_label(res.config.oracle.kind)}) = 0")
    for name in names:
        mean, err = mean_and_stderr(cumulative(res.rows, name, column))
        t = np.arange(1, len(mean) + 1)
        color, style = COLORS[position[name] % len(COLORS)], "-" if position[name] < len(COLORS) else "--"
        if err is not None:
            ax.fill_between(t, mean - err, mean + err, color=color, alpha=0.2, linewidth=0)
        ax.plot(t, mean, color=color, linestyle=style, linewidth=2, solid_capstyle="round", solid_joinstyle="round", label=name)
    ax.margins(x=0)
    ax.set_title(PANELS[column], loc="left", color=_INK, fontsize=11)
    ax.set_xlabel("round t", color=_MUTED)
    ax.grid(axis="y", color=_GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(colors=_MUTED, length=0)
    for side in ax.spines.values():
        side.set_visible(False)


def _label_ends(ax, res: Results, names: list[str], column: str) -> None:
    """Value at the end of each line, unless it would collide. After the limits of the axis are final."""
    lo, hi = ax.get_ylim()
    last = -np.inf
    for y in sorted(float(cumulative(res.rows, n, column)[:, -1].mean()) for n in names):
        if y - last > 0.055 * (hi - lo):
            ax.annotate(f"{y:.3g}", (res.config.instance.n_rounds, y), xytext=(5, 0), textcoords="offset points", va="center", color=_INK, fontsize=9)
            last = y


def _figure(res: Results, names: list[str], what: str, path: Path) -> None:
    columns = [c for c in PANELS if all(r[c] is not None for r in res.rows)]
    fig = Figure(figsize=(6.4 * len(columns), 5.2), facecolor="white", layout="constrained")
    FigureCanvasAgg(fig)
    axes = np.atleast_1d(fig.subplots(1, len(columns), sharey=True))  # same unit: the two regrets can be compared
    for ax, column in zip(axes, columns):
        _panel(ax, res, names, column)
    for ax, column in zip(axes, columns):
        _label_ends(ax, res, names, column)
    axes[0].set_ylabel("cumulated regret [expected reward]", color=_MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles[1:] + handles[:1], labels[1:] + labels[:1], frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, fontsize=9, labelcolor=_INK, loc="upper left")
    n = len(res.seeds)
    band = "band: ± 1 standard error" if n > 1 else "one seed: no band"
    fig.suptitle(f"{res.config.name}, {what}: mean over {n} seed{'s' * (n > 1)}, {band}", x=0.01, ha="left", color=_INK, fontsize=12)
    fig.supxlabel(f"π* is myopic and uses the {res.config.oracle.kind} oracle: it is not an upper bound, the regret may be negative. This is not an α-regret (A24).", x=0.01, ha="left", color=_MUTED, fontsize=8.5)
    fig.savefig(path, dpi=150)


def plot_regret(res: Results, folder: str | Path) -> list[Path]:
    """Write ``regret.png`` with every learner and ``regret_learning.png`` with only those that learn.

    One panel per regret. In the first figure the references that do not learn set the scale; the
    second one is written only when it differs from the first.
    """
    every = [x.label for x in res.config.learners]
    learning = [x.label for x in res.config.learners if x.kind in LEARNING]
    out = [Path(folder) / "regret.png"]
    _figure(res, every, "all learners", out[0])
    if learning and learning != every:
        out.append(Path(folder) / "regret_learning.png")
        _figure(res, learning, "learning algorithms only", out[1])
    return out
