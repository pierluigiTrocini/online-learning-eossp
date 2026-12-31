"""How good is the greedy oracle? The same round problems solved by the greedy and exactly.

The problems are those a learner meets along its own episode, played with the greedy oracle.
Two ratios are kept apart: the observed one, greedy over optimum, exists only where the optimum
is proven; the certified one, greedy over a proven upper bound, exists for every round.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from eosol.core.learners import KnownTheta, make_learner
from eosol.core.milp import MilpOracle
from eosol.core.oracles import GreedyOracle, Solution, plan_value, quick_upper_bound
from eosol.core.plan import RoundProblem
from eosol.online.config import OnlineConfig
from eosol.online.regret import REFERENCE
from eosol.online.report import markdown_table
from eosol.online.runner import make_world, run_episode
from eosol.seeding import SeedManager

COLUMNS = (
    "instance", "seed", "learner", "t", "n_satellites", "n_tasks", "n_targets", "greedy", "milp", "proven", "quick_bound", "best_bound",
    "observed_ratio", "certified_quick", "certified_best", "greedy_s", "milp_s",
)


@dataclass(frozen=True)
class ScoredProblem:
    """A round problem with the scores that ``learner`` gave to its tasks."""

    instance: str
    seed: int
    learner: str
    scores: np.ndarray
    problem: RoundProblem


class _Recorder(GreedyOracle):
    """Greedy oracle that keeps what it was asked. The rounds of E never reach an oracle."""

    def __init__(self) -> None:
        self.asked: list[tuple[np.ndarray, RoundProblem]] = []

    def solve_full(self, scores: np.ndarray, problem: RoundProblem) -> Solution:
        self.asked.append((np.array(scores, dtype=float), problem))
        return super().solve_full(scores, problem)


def pick(items: Sequence, n: int = 3) -> list:
    """The first ``n``, the ``n`` in the middle and the last ``n`` items; all of them if they are not more than 3n."""
    if len(items) <= 3 * n:
        return list(items)
    middle = (len(items) - n) // 2
    return [*items[:n], *items[middle : middle + n], *items[len(items) - n :]]


def collect_problems(cfg: OnlineConfig, seed: int, n: int = 3) -> list[ScoredProblem]:
    """Problems of π* and of every learner of ``cfg``, each along its own episode with the greedy.

    Only rounds decided by the learner count: ``n`` early, ``n`` central and ``n`` late ones.
    """
    seeds, out = SeedManager(seed), []
    world = make_world(cfg, seeds)
    k = world.instance.meta.n_classes
    learners = [(REFERENCE, KnownTheta(world.outcomes)), *((x.label, make_learner(x, cfg.outcomes, k, seeds)) for x in cfg.learners)]
    for label, learner in learners:
        oracle = _Recorder()
        run_episode(world.instance, world.outcomes, learner, oracle, delay=world.delay, emergency=world.emergency, allow_in_flight=cfg.allow_in_flight)
        out += [ScoredProblem(cfg.name, seed, label, s, p) for s, p in pick(oracle.asked, n)]
    return out


def _ratio(value: float, bound: float) -> float:
    return value / bound if bound > 0 else 1.0


def benchmark(x: ScoredProblem, time_limit_s: float = 60.0) -> dict:
    """One row of the table: the greedy and the exact oracle on one problem.

    ``milp_s`` includes the construction of the model, which the time limit does not.
    """
    c0 = time.perf_counter()
    plan = GreedyOracle().solve(x.scores, x.problem)
    c1 = time.perf_counter()
    exact = MilpOracle(time_limit_s).solve_full(x.scores, x.problem)
    c2 = time.perf_counter()
    greedy, quick = plan_value(x.scores, x.problem, plan), quick_upper_bound(x.scores, x.problem)
    best = min(quick, exact.bound)
    return dict(
        instance=x.instance, seed=x.seed, learner=x.learner, t=x.problem.t,
        n_satellites=len(x.problem.satellites), n_tasks=len(x.problem), n_targets=len(np.unique(x.problem.tasks.target)),
        greedy=greedy, milp=exact.value, proven=exact.optimal, quick_bound=quick, best_bound=best,
        observed_ratio=_ratio(greedy, exact.value) if exact.optimal else None,
        certified_quick=_ratio(greedy, quick), certified_best=_ratio(greedy, best), greedy_s=c1 - c0, milp_s=c2 - c1,
    )


def summarize(rows: Sequence[dict], by: Sequence[str] = ("instance",)) -> list[dict]:
    """One row per group of problems with the same values of ``by``, in the order they appear.

    The observed ratio counts the proven problems only, ``n_proven`` of them; the certified ones count all.
    """
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in by), []).append(r)
    out = []
    for key, group in groups.items():
        observed = [r["observed_ratio"] for r in group if r["proven"]]
        seconds = [r["milp_s"] for r in group]
        row = dict(
            **dict(zip(by, key)), n_problems=len(group), n_proven=len(observed),
            tasks_min=min(r["n_tasks"] for r in group), tasks_max=max(r["n_tasks"] for r in group),
            milp_median_s=float(np.median(seconds)), milp_max_s=max(seconds), greedy_max_s=max(r["greedy_s"] for r in group),
            observed_mean=float(np.mean(observed)) if observed else None, observed_min=min(observed, default=None),
        )
        for k in ("certified_quick", "certified_best"):
            row |= {f"{k}_mean": float(np.mean([r[k] for r in group])), f"{k}_min": min(r[k] for r in group)}
        out.append(row)
    return out


NOTES = """\
- **Observed**: greedy over optimum, only on the problems whose optimum is proven. It is an estimate for problems like these, not a guarantee, and it leaves out the hardest ones when some are not proven.
- **Certified**: greedy over a proven upper bound, on every problem. It holds round by round, but a loose bound lowers it: it is not the loss of the greedy. "Quick" uses the bound that needs no solver, "best" also the one of the integer model.
- The ratios are on the scores of the learner, not on the reward. The problems of one episode are not independent.
"""


def markdown(rows: Sequence[dict], time_limit_s: float) -> str:
    """Readable tables: per instance, and per instance and learner."""
    percent = lambda x: "–" if x is None else f"{100 * x:.1f}%"  # noqa: E731
    out = ["# Greedy oracle against the optimum", "", f"Exact oracle limited to {time_limit_s:g} s per round. Mean / minimum of every ratio.", "", NOTES]
    for title, by in (("Per instance", ("instance",)), ("Per instance and learner", ("instance", "learner"))):
        body = [
            [*(r[k] for k in by), f"{r['tasks_min']}–{r['tasks_max']}", f"{r['n_proven']}/{r['n_problems']}", f"{r['milp_median_s']:.1f} / {r['milp_max_s']:.1f}",
             *(f"{percent(r[f'{k}_mean'])} / {percent(r[f'{k}_min'])}" for k in ("observed", "certified_quick", "certified_best"))]
            for r in summarize(rows, by)
        ]
        out += [f"## {title}", "", *markdown_table([*by, "tasks", "proven", "MILP, median / max [s]", "observed", "certified, quick", "certified, best"], body)]
    return "\n".join(out)
