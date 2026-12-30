"""Is a scenario worth an experiment? Measures taken before choosing it.

Learning needs competition between targets and enough observations of every class while θ stays
about the same; the exact oracle needs rounds that are not too large.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np

from eosol.core.learners import KnownTheta, Learner, WindowStatistics, make_learner
from eosol.core.milp import MilpOracle, make_oracle
from eosol.core.oracles import GreedyOracle, plan_value
from eosol.core.outcomes import Feedback
from eosol.core.plan import Plan, RoundProblem
from eosol.online.config import OnlineConfig
from eosol.online.instance import competition_ratio
from eosol.online.runner import make_world, run_episode
from eosol.seeding import SeedManager

ENOUGH = 5  # observations of a class, to call it observed


class CountingLearner:
    """Learner that also counts what it observed: outcomes per class in the last ``window`` rounds.

    ``counts`` has one row per round after the first ``window`` ones, when the window is full.
    """

    def __init__(self, learner: Learner, n_classes: int, window: int) -> None:
        self.name, self._learner, self._window = learner.name, learner, window
        self._stats, self.counts = WindowStatistics(n_classes, window), []

    def update(self, feedback: Sequence[Feedback]) -> None:
        self._stats.update(feedback)
        self._learner.update(feedback)

    def select(self, problem: RoundProblem) -> np.ndarray:
        if problem.t > self._window:
            self.counts.append(self._stats.counts(problem.t)[0])
        return self._learner.select(problem)


def measure_seed(cfg: OnlineConfig, seed: int, label: str, window: int = 40, milp_rounds: int = 3, time_limit_s: float = 60.0) -> dict:
    """Measures of one seed.

    Args:
        cfg: Experiment.
        seed: Master seed.
        label: Learner whose observations and problems are measured.
        window: Rounds in which the observations are counted.
        milp_rounds: Rounds, evenly spaced, whose problem is also solved exactly.
        time_limit_s: Limit of the exact solver.
    """
    seeds, h, k = SeedManager(seed), cfg.instance.n_rounds, cfg.instance.n_classes
    if not window < h:
        raise ValueError("the window must be shorter than the episode")
    world, oracle = make_world(cfg, seeds), make_oracle(cfg.oracle)
    common = dict(delay=world.delay, emergency=world.emergency, allow_in_flight=cfg.allow_in_flight)
    ratio = competition_ratio(world.instance)
    capacity = np.mean([len(np.unique(p.target)) for p in world.instance.rounds]) / ratio if ratio else np.inf
    reference = run_episode(world.instance, world.outcomes, KnownTheta(world.outcomes), oracle, **common)

    learner = CountingLearner(make_learner(cfg.learner(label), cfg.outcomes, k, seeds), k, window)
    sampled = set(np.linspace(window, h, milp_rounds + 2)[1:-1].round().astype(int).tolist())
    problems: list[RoundProblem] = []
    n_tasks: list[int] = []  # of the problems, not of the plans

    def keep(problem: RoundProblem, plan: Plan, controlled: bool) -> None:
        n_tasks.append(len(problem))
        if problem.t in sampled:
            problems.append(problem)

    run_episode(world.instance, world.outcomes, learner, oracle, on_plan=keep, **common)
    counts, truth = np.array(learner.counts), KnownTheta(world.outcomes)
    exact, seconds, proven, greedy = MilpOracle(time_limit_s), [], [], []
    for problem in problems:
        mu, c0 = truth.select(problem), time.perf_counter()
        best = exact.solve_full(mu, problem)
        seconds.append(time.perf_counter() - c0)
        proven.append(best.optimal)
        greedy.append(plan_value(mu, problem, GreedyOracle().solve(mu, problem)) / best.value if best.value > 0 else 1.0)
    return dict(
        competition=ratio, competition_along_reference=float(np.mean([r.n_visible for r in reference]) / capacity), images_per_round=float(capacity),
        tasks_mean=float(np.mean(n_tasks)), tasks_max=max(n_tasks),
        observations=float(counts.mean()), observed_enough=float((counts >= ENOUGH).mean()), never_observed=float((counts == 0).mean()),
        milp_s=seconds, milp_proven=proven, greedy_over_milp=greedy,
    )


def summarize_measures(rows: Sequence[dict]) -> dict:
    """Mean over the seeds; for the tasks and the solver also the worst case."""
    out = {k: float(np.mean([r[k] for r in rows])) for k, v in rows[0].items() if not isinstance(v, list)}
    out["tasks_max"] = max(r["tasks_max"] for r in rows)
    seconds, proven, greedy = ([x for r in rows for x in r[k]] for k in ("milp_s", "milp_proven", "greedy_over_milp"))
    solver = dict(milp_mean_s=float(np.mean(seconds)), milp_max_s=max(seconds), milp_proven=f"{sum(proven)}/{len(proven)}", greedy_mean=float(np.mean(greedy)), greedy_min=min(greedy)) if seconds else {}
    return {**out, **solver}
