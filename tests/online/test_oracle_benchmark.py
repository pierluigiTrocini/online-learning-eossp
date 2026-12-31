"""Step M4: greedy and exact oracle on the problems of an episode."""

from pathlib import Path

import numpy as np
import pytest
from problems import specs

from eosol.config.models import Emergency
from eosol.core.learners import KnownTheta
from eosol.core.oracles import GreedyOracle
from eosol.online.config import load_online_config
from eosol.online.oracle_benchmark import COLUMNS, benchmark, collect_problems, markdown, pick, summarize
from eosol.online.runner import make_world, replay_learner
from eosol.seeding import SeedManager

BASE = load_online_config(Path(__file__).parents[2] / "configs" / "online" / "synthetic_small.yaml")


def small(n_rounds=14, **kw):
    inst = BASE.instance.model_copy(update={"n_rounds": n_rounds, "arrivals_per_round": 6})
    return BASE.model_copy(update={"instance": inst, "learners": specs("ucb", "thompson"), **kw})


def test_pick():
    assert pick(range(2, 16)) == [2, 3, 4, 7, 8, 9, 13, 14, 15]
    assert pick(range(9)) == list(range(9)) and pick([4, 7]) == [4, 7] and pick([]) == []
    assert pick(range(10)) == [0, 1, 2, 3, 4, 5, 7, 8, 9] and pick(range(5), 1) == [0, 2, 4]


def test_problems_are_those_of_the_runner():
    """Same problems and same plans as an episode of the runner; the rounds of E are left out."""
    cfg = small(emergency=Emergency(rounds=[1, 6]), max_delay_rounds=2)
    got = collect_problems(cfg, 3)
    labels = ["known_theta", *(x.label for x in cfg.learners)]
    assert [x.learner for x in got] == [n for n in labels for _ in range(9)] and {x.instance for x in got} == {cfg.name}
    truth = KnownTheta(make_world(cfg, SeedManager(3)).outcomes)
    for label in labels:
        seen, mine = {}, [x for x in got if x.learner == label]
        replay_learner(cfg, 3, label, lambda problem, plan, controlled: seen.update({problem.t: (problem, plan)}))
        assert [x.problem.t for x in mine] == [2, 3, 4, 7, 8, 9, 12, 13, 14]
        for x in mine:
            problem, plan = seen[x.problem.t]
            assert problem.tasks.task_id.tolist() == x.problem.tasks.task_id.tolist()
            assert GreedyOracle().solve(x.scores, x.problem) == plan
            if label == "known_theta":
                assert np.array_equal(x.scores, truth.select(problem))


def test_rows():
    problems = collect_problems(small(n_rounds=5), 0)
    assert len(problems) == 15
    rows = [benchmark(x) for x in problems]
    for r in rows:
        assert tuple(r) == COLUMNS and r["proven"]
        assert 0 < r["greedy"] <= r["milp"] * (1 + 1e-6) and r["milp"] <= r["best_bound"] * (1 + 1e-6) and r["best_bound"] <= r["quick_bound"]
        assert r["observed_ratio"] == pytest.approx(r["greedy"] / r["milp"])
        assert r["certified_quick"] <= r["certified_best"] <= r["observed_ratio"] * (1 + 1e-6)
    assert min(r["observed_ratio"] for r in rows) < 1  # otherwise the test says nothing


def test_unproven_rounds_have_no_observed_ratio():
    rows = [benchmark(x, time_limit_s=1e-6) for x in collect_problems(small(n_rounds=5), 0)]
    unproven = [r for r in rows if not r["proven"]]
    assert unproven and all(r["observed_ratio"] is None and 0 < r["certified_best"] <= 1 for r in unproven)


def _row(instance, learner, proven, observed, quick, best, milp_s, n_tasks=10):
    return dict(instance=instance, learner=learner, proven=proven, observed_ratio=observed, certified_quick=quick, certified_best=best, milp_s=milp_s, greedy_s=0.01, n_tasks=n_tasks)


def test_summary_by_hand():
    rows = [
        _row("a", "x", True, 1.0, 0.8, 1.0, 2.0), _row("a", "x", True, 0.9, 0.7, 0.9, 4.0, n_tasks=30),
        _row("a", "y", False, None, 0.6, 0.65, 60.0), _row("b", "x", False, None, 0.5, 0.5, 61.0),
    ]
    a, b = summarize(rows)
    assert (a["instance"], a["n_problems"], a["n_proven"], a["tasks_min"], a["tasks_max"]) == ("a", 3, 2, 10, 30)
    assert (a["observed_mean"], a["observed_min"]) == (pytest.approx(0.95), 0.9)  # the unproven problem is out
    assert (a["certified_quick_mean"], a["certified_quick_min"]) == (pytest.approx(0.7), 0.6)
    assert (a["certified_best_mean"], a["certified_best_min"]) == (pytest.approx(0.85), 0.65)
    assert (a["milp_median_s"], a["milp_max_s"]) == (4.0, 60.0)
    assert (b["n_proven"], b["observed_mean"], b["observed_min"]) == (0, None, None)
    assert [(r["instance"], r["learner"], r["n_problems"]) for r in summarize(rows, ("instance", "learner"))] == [("a", "x", 2), ("a", "y", 1), ("b", "x", 1)]
    text = markdown(rows, 60)
    assert "| a | 10–30 | 2/3 | 4.0 / 60.0 | 95.0% / 90.0% | 70.0% / 60.0% | 85.0% / 65.0% |" in text and "| b | 10–10 | 0/1 | 61.0 / 61.0 | – / – |" in text
