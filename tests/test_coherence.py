"""Step M5.5: the same learner gives the same plans in the simulator and in the abstract level."""

import copy

import pytest
from closed_loop import TS, UCB, scenario

from eosol.bridge.coherence import compare_levels
from eosol.logging.episode_log import LogSink, read_log
from eosol.sim.episode import run_episode


@pytest.fixture(scope="module", params=[UCB, TS, "known_theta"], ids=str)
def log(request, tmp_path_factory):
    folder = tmp_path_factory.mktemp("log") / "run"
    run_episode(scenario(), LogSink(folder), policy=request.param)
    return read_log(folder)


def test_same_plans_and_regret(log):
    got = compare_levels(log)
    assert got["n_planned"] == len(log["plans"]) > 0 and any(r["t_feedback"] and r["t_feedback"] <= 4 for r in log["feedback"])
    assert got["explained"]
    if not got["n_lost"]:
        assert got["first_different"] is None
    assert got["max_value_difference"] < 1e-5 and got["max_regret_difference"] < 1e-5


def test_a_difference_needs_a_cause(log):
    """Change the log: a plan with a task less, then a lost task before it."""
    fake = copy.deepcopy(log)
    for r in fake["feedback"]:
        r["status"] = "observed" if r["status"] == "not_executed" else r["status"]
    fake["plans"].remove(next(r for r in fake["plans"] if r["t"] == 3))
    got = compare_levels(fake)
    assert (got["first_different"], got["lost_before"], got["explained"]) == (3, [], False)
    lost = next(r for r in fake["feedback"] if r["t"] == 1)
    lost["status"] = "not_executed"
    got = compare_levels(fake)
    assert got["explained"] and [x["task_id"] for x in got["lost_before"]] == [lost["task_id"]]


def test_what_cannot_be_repeated(log):
    for change in (dict(learner=None), dict(warm_start={"seed": 1}), dict(stream_seeds={})):
        with pytest.raises(ValueError):
            compare_levels({**log, "meta": {**log["meta"], **change}})
