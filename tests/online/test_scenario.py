"""Step M3.4: measures of a scenario."""

from pathlib import Path

import numpy as np
import pytest
from problems import specs

from eosol.core.outcomes import NOT_EXECUTED, OBSERVED, Feedback
from eosol.online.config import load_online_config
from eosol.online.runner import replay_learner
from eosol.online.scenario import CountingLearner, measure_seed, summarize_measures

BASE = load_online_config(Path(__file__).parents[2] / "configs" / "online" / "synthetic_small.yaml")


def small(**kw):
    inst = BASE.instance.model_copy(update={"n_rounds": 14, "arrivals_per_round": 10})
    return BASE.model_copy(update={"instance": inst, "learners": specs("ucb", "priority"), **kw})


class _Silent:
    name = "silent"

    def update(self, feedback):
        pass

    def select(self, problem):
        return None


def test_counts_by_hand():
    """Window of 2 rounds: the outcomes executed in t − 2 and t − 1, whenever they arrive."""
    problem = lambda t: type("P", (), {"t": t})()  # noqa: E731
    fb = lambda s, c, status=OBSERVED: Feedback("x", s, c, status, 1 if status == OBSERVED else None, None)  # noqa: E731
    x = CountingLearner(_Silent(), 3, 2)
    arrivals = {2: [fb(1, 0), fb(1, 0), fb(1, 2)], 3: [fb(2, 1), fb(2, 1, NOT_EXECUTED)], 4: [fb(1, 1), fb(3, 0)]}
    for t in range(1, 5):
        x.update(arrivals.get(t, []))
        x.select(problem(t))
    assert [c.tolist() for c in x.counts] == [[2, 1, 1], [1, 1, 0]]  # rounds 3 and 4; the late outcome of round 1 is out


def test_measures_against_the_plans():
    """Without delay the observations of a window are the tasks planned in it."""
    cfg, w = small(), 5
    got = measure_seed(cfg, 0, "priority", window=w, milp_rounds=2)
    planned, n_tasks = [], []

    def record(problem, plan, controlled):
        cell = dict(zip(problem.tasks.task_id.tolist(), problem.cell.tolist()))
        planned.append(np.bincount([cell[x] for path in plan.paths for x in path], minlength=8))
        n_tasks.append(len(problem))

    replay_learner(cfg, 0, "priority", record)
    counts = np.array([sum(planned[t - 1 - w : t - 1]) for t in range(w + 1, 15)])
    assert got["observations"] == pytest.approx(counts.mean()) and got["never_observed"] == pytest.approx((counts == 0).mean())
    assert got["observed_enough"] == pytest.approx((counts >= 5).mean())
    assert (got["tasks_mean"], got["tasks_max"]) == (pytest.approx(np.mean(n_tasks)), max(n_tasks))
    assert got["images_per_round"] == pytest.approx(10) and len(got["milp_s"]) == 2 and all(got["milp_proven"])
    assert all(0 < x <= 1 + 1e-9 for x in got["greedy_over_milp"])


def test_summary_and_errors():
    rows = [measure_seed(small(), s, "ucb", window=5, milp_rounds=n) for s, n in ((0, 1), (1, 1))]
    s = summarize_measures(rows)
    assert s["tasks_max"] == max(r["tasks_max"] for r in rows) and s["competition"] == pytest.approx(np.mean([r["competition"] for r in rows]))
    assert s["milp_proven"] == "2/2"
    assert "milp_mean_s" not in summarize_measures([measure_seed(small(), 0, "ucb", window=5, milp_rounds=0)])
    with pytest.raises(ValueError, match="shorter"):
        measure_seed(small(), 0, "ucb", window=14)
