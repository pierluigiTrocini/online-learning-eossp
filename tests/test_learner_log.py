"""Step M5.4: tables ``learner_cells``, ``choices`` and ``regret``."""

import json
from pathlib import Path

import numpy as np
import pytest
from closed_loop import TS, UCB, scenario

from eosol.core.learners import make_learner
from eosol.core.oracles import GreedyOracle
from eosol.logging.episode_log import LogSink, read_log
from eosol.logging.events import LOG_SCHEMA_VERSION, TABLES, TABLES_V7
from eosol.policies.plans import make_plan_policy
from eosol.seeding import SeedManager
from eosol.sim import episode
from eosol.sim.episode import run_episode


@pytest.fixture(scope="module", params=[UCB, TS, "known_theta", "greedy"], ids=str)
def run(request, tmp_path_factory):
    """Policy, log on disk and, per round, problem and scores of an episode."""
    seen, folder = {}, tmp_path_factory.mktemp("log") / "run"

    def make(*args):
        policy = make_plan_policy(*args)
        inner = policy.plan

        def plan(problem):
            out = inner(problem)
            seen[problem.t] = (problem, policy.last.scores)
            return out

        policy.plan = plan
        return policy

    with pytest.MonkeyPatch.context() as m:
        m.setattr(episode, "make_plan_policy", make)
        run_episode(scenario(), LogSink(folder), policy=request.param)
    return request.param, folder, read_log(folder), seen


def test_cells(run):
    spec, _, log, _ = run
    rows = log["learner_cells"]
    if isinstance(spec, str):
        assert rows == []
        return
    assert [(r["t"], r["cell_id"]) for r in rows] == [(t, c) for t in range(1, 5) for c in range(72)]
    theta = {r["t"]: r["theta"] for r in log["theta"]}
    for t in range(1, 5):
        mine = [r for r in rows if r["t"] == t]
        known = [f for f in log["feedback"] if f["status"] == "observed" and f["controlled"] and f["t_feedback"] <= t]
        assert [r["n"] for r in mine] == np.bincount([f["cell_id"] for f in known], minlength=72).tolist()
        assert [r["s"] for r in mine] == np.bincount([f["cell_id"] for f in known], [f["clear_sky"] for f in known], minlength=72).tolist()
        assert [r["theta"] for r in mine] == theta[t]
        for r in mine:
            if r["index"] is not None and r["estimate"] is not None:
                assert r["index"] == pytest.approx(r["estimate"] + r["bonus"], abs=3e-6)
        assert all(0 <= r["low"] <= r["high"] <= 1 and (r["estimate"] is None or r["low"] <= r["estimate"] <= r["high"]) for r in mine)
        if spec == UCB:
            assert all((r["low"], r["high"]) == (0, 1) for r in mine if r["n"] == 0) and all(r["high"] == r["index"] for r in mine)
            assert all((r["estimate"] is None) == (r["n"] == 0) and (r["n"] > 0 or r["index"] == 1) for r in mine)
        else:  # nothing is drawn in the round of E
            assert all((r["index"] is None) == (t == 2) and r["estimate"] is not None for r in mine)
    assert any(r["n"] for r in rows)


def test_choices(run):
    spec, _, log, seen = run
    rows = log["choices"]
    assert {r["t"] for r in rows} == {1, 3, 4}
    for t, (problem, scores) in seen.items():
        mine = [r for r in rows if r["t"] == t]
        assert {r["task_id"] for r in mine} == {p["task_id"] for p in log["plans"] if p["t"] == t}
        for r in mine:
            n = problem.index[r["task_id"]]
            assert r["score"] == pytest.approx(scores[n], abs=1e-6) and r["cell_id"] == problem.cell[n] and r["weight"] == pytest.approx(problem.weight[n], abs=1e-6)
            if isinstance(spec, str):
                assert r["estimate"] is r["bonus"] is r["exploration"] is None
            elif r["estimate"] is not None:
                assert r["score"] == pytest.approx(r["weight"] * (r["estimate"] + r["bonus"]), abs=5e-6)
            else:
                assert r["exploration"] is True  # a class never observed
        if not isinstance(spec, str):  # solved again without the bonus, from the logged estimates
            estimate = np.array([x["estimate"] or 0.0 for x in log["learner_cells"] if x["t"] == t])
            plan = set(GreedyOracle().solve(problem.weight * estimate[problem.cell], problem).task_ids)
            assert [r["exploration"] for r in mine] == [r["task_id"] not in plan for r in mine]


def test_regret(run):
    spec, _, log, _ = run
    rows = log["regret"]
    assert [(r["t"], r["controlled"]) for r in rows] == [(1, True), (2, False), (3, True), (4, True)]
    assert (rows[1]["per_round_regret"], rows[1]["trajectory_regret"], rows[1]["comparison"], rows[1]["certified_ratio"]) == (0, 0, None, None)
    for r in rows[:1] + rows[2:]:
        assert r["per_round_regret"] == pytest.approx(r["comparison"] - r["value"], abs=2e-6) and 0 < r["certified_ratio"] <= 1
        assert r["trajectory_regret"] == (0 if spec == "known_theta" else None)
    assert sum(r["per_round_regret"] for r in rows) == pytest.approx(log["summary"]["regret"]["per_round_regret"], abs=5e-6)


def test_files(run):
    _, folder, log, _ = run
    assert log["meta"]["log_schema_version"] == LOG_SCHEMA_VERSION == 9

    def refuse(x):
        raise AssertionError(f"{x} is not JSON")

    for f in folder.iterdir():  # Python would accept NaN, a browser does not
        for line in f.read_text().splitlines() if f.suffix == ".jsonl" else [f.read_text()]:
            json.loads(line, parse_constant=refuse)
    for name in set(TABLES) - set(TABLES_V7):  # a log of schema 7 is still readable
        (folder / f"{name}.jsonl").rename(folder / f"{name}.off")
    old = read_log(folder)
    assert set(TABLES_V7) <= set(old) and old["plans"] == log["plans"] and "regret" not in old


def test_an_older_log_on_disk():
    folder = Path(__file__).parents[1] / "runs" / "walker_4sat_full-s0-greedy"
    if not folder.exists():
        pytest.skip("local log not available")
    log = read_log(folder)
    assert log["meta"]["log_schema_version"] <= LOG_SCHEMA_VERSION and log["rounds"]


def test_inspection_does_not_change_the_draws():
    """Logging must not consume random numbers: same θ̃ with and without inspection."""
    cfg = scenario()
    a, b = (make_learner(TS, cfg.outcomes, 72, SeedManager(0)) for _ in range(2))
    problem = type("P", (), dict(t=1, cell=np.arange(72), weight=np.ones(72), priority=np.ones(72)))()
    for _ in range(3):
        x = a.select(problem)
        a.inspect(1)
        assert np.array_equal(x, b.select(problem))
