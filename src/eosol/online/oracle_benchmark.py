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
