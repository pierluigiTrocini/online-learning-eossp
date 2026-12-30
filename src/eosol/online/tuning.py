"""Choice of W and ξ on seeds that are not those of the results (D6).

Criterion: smallest trajectory regret (A21) at the end of the episode, averaged over the seeds and
the environments. UCB and Thompson sampling are tuned separately, with the same criterion. The
same seeds are used in every environment, so two settings are compared seed by seed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from eosol.config.models import GreedySpec, LearnerSpec, ThompsonLearner, UcbLearner
from eosol.online.config import Exact, OnlineConfig
from eosol.online.regret import cumulative, mean_and_stderr
from eosol.online.runner import Results

WINDOWS: tuple[int | None, ...] = (20, 40, 80, 160, None)
XIS: tuple[float, ...] = (0.03, 0.1, 0.2, 0.5)
REGRETS = ("pseudo_regret", "per_round_regret")


def grid(windows: Sequence[int | None] = WINDOWS, xis: Sequence[float] = XIS) -> list[LearnerSpec]:
    """Every combination for UCB, and every window for Thompson sampling."""
    name = lambda w: "none" if w is None else str(w)  # noqa: E731
    return [UcbLearner(label=f"ucb_w{name(w)}_xi{xi:g}", window=w, xi=xi) for w in windows for xi in xis] + [ThompsonLearner(label=f"ts_w{name(w)}", window=w) for w in windows]


def tuning_config(cfg: OnlineConfig, learners: Sequence[LearnerSpec], seeds: Sequence[int]) -> OnlineConfig:
    """``cfg`` with the grid as learners, the greedy oracle and nothing solved exactly.

    Raises:
        ValueError: A tuning seed is also a seed of the results of ``cfg``.
    """
    evaluation = range(cfg.first_seed, cfg.first_seed + cfg.n_seeds)
    if common := sorted(set(seeds) & set(evaluation)):
        raise ValueError(f"seeds {common} are used for the results of {cfg.name!r} ({evaluation[0]}-{evaluation[-1]}): tune on other seeds")
    return OnlineConfig.model_validate({**cfg.model_dump(), "learners": [x.model_dump() for x in learners], "oracle": GreedySpec(), "exact": Exact(), "per_round_regret": True})


def final_regrets(res: Results) -> dict[str, dict[str, np.ndarray]]:
    """Regret -> learner -> value at the end of the episode, one per seed."""
    return {c: {x.label: cumulative(res.rows, x.label, c)[:, -1] for x in res.config.learners} for c in REGRETS}


@dataclass(frozen=True)
class Choice:
    """Best setting of a family of learners, and how much the others lose."""

    best: str
    score: float  # mean regret over seeds and environments
    stderr: float | None
    excess: dict[str, tuple[float, float | None]]  # setting -> regret above the best one, paired by seed: mean and standard error
    neighbours: tuple[str, ...]  # settings one step away in the grid
    edges: tuple[str, ...]  # parameters at the edge of the grid
    best_equal_weight: str | None  # choice when every environment has the same weight; None if not defined


def choose(specs: Sequence[LearnerSpec], values: Sequence[dict[str, np.ndarray]]) -> Choice:
    """Choose among the learners ``specs``, all of one kind.

    Args:
        specs: Settings compared: the full grid of their windows and ξ.
        values: One entry per environment: label -> regret of each seed.
    """
    labels = [x.label for x in specs]
    by_seed = {n: np.mean([v[n] for v in values], axis=0) for n in labels}
    best = min(labels, key=lambda n: by_seed[n].mean())
    axes = dict(window=list(dict.fromkeys(x.window for x in specs)), xi=list(dict.fromkeys(getattr(x, "xi", None) for x in specs)))
    place = {x.label: tuple(axes[k].index(getattr(x, k, None)) for k in axes) for x in specs}
    here = place[best]
    lowest = [min(float(v[n].mean()) for n in labels) for v in values]
    relative = {n: np.mean([v[n].mean() / low for v, low in zip(values, lowest)]) for n in labels} if min(lowest) > 0 else None
    pair = lambda x: tuple(None if y is None else float(y) for y in mean_and_stderr(x))  # noqa: E731
    return Choice(
        best, *pair(by_seed[best]),
        excess={n: pair(by_seed[n] - by_seed[best]) for n in labels},
        neighbours=tuple(n for n in labels if sum(abs(a - b) for a, b in zip(place[n], here)) == 1),
        edges=tuple(k for k, i in zip(axes, here) if len(axes[k]) > 1 and i in (0, len(axes[k]) - 1)),
        best_equal_weight=min(labels, key=relative.get) if relative else None,
    )
