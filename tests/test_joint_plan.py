"""Step C2 (R3): joint plans executed by BSK-RL."""

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from eosol.config import load_config
from eosol.config.models import ScenarioConfig
from eosol.core.plan import InfeasiblePlan, Plan
from eosol.logging.events import MemorySink
from eosol.seeding import SeedManager
from eosol.sim.builder import build_env
from eosol.sim.episode import run_episode
from eosol.sim.recorder import EpisodeRecorder, StepLoop
from eosol.sim.round_env import RoundEnv
from eosol.sim.tasks import TaskCatalog

SCEN = Path(__file__).parents[1] / "configs" / "scenarios"


def _cfg(rounds=2, name="minimal_1sat", satellite=None):
    cfg = load_config(SCEN / f"{name}.yaml")
    return cfg.model_copy(update={
        "horizon": cfg.horizon.model_copy(update={"n_rounds": rounds}),
        "features": cfg.features.model_copy(update={"joint_plan": True}),
        "cells": cfg.cells.model_copy(update={"targets_per_cell": 20}),
        "satellite": cfg.satellite.model_copy(update=satellite or {}),
    })


def _env(cfg):
    """Round environment ready for round 1, with its log."""
    seeds, sink = SeedManager(0), MemorySink()
    built = build_env(cfg, seeds)
    rec = EpisodeRecorder(cfg, built, sink)
    built.env.reset(seed=seeds.bsk_seed)
    env = RoundEnv(StepLoop(cfg, built, rec), cfg.horizon.n_rounds, TaskCatalog(cfg, built), joint_plan=True)
    obs, _ = env.reset()
    return env, obs, sink


def _spaced(problem, gap, n, after=300):
    """First ``n`` tasks on distinct targets, at least ``gap`` seconds apart."""
    out, used, t = [], set(), after
    for k, (s, i) in enumerate(zip(problem.tasks.start_s.tolist(), problem.tasks.target.tolist())):
        if s >= t and i not in used:
            out.append(problem.tasks.task_id[k])
            used.add(i)
            t = s + gap
    return tuple(out[:n])


@pytest.fixture(scope="module")
def episode():
    sink = MemorySink()
    run_episode(_cfg(), sink)
    return sink


def test_plans_are_logged_and_respect_the_budgets(episode):
    plans, summary = episode.tables["plans"], episode.summary
    assert len(plans) == summary["n_planned"] > 5
    assert summary["n_executed"] == sum(p["status"] == "executed" for p in plans) == summary["n_acquisitions"]
    assert summary["n_executed"] >= 0.9 * summary["n_planned"]
    for r in episode.tables["rounds"]:
        for s in r["planned"]:
            mine = [p for p in plans if p["t"] == r["t"] and p["sat"] == s["sat"]]
            assert len(mine) == r["n_planned"]
            assert sum(p["memory"] for p in mine) == pytest.approx(s["memory"]) and s["memory"] <= 10 + 1e-6
            assert sum(p["energy_j"] for p in mine) == pytest.approx(s["energy_j"], abs=0.1) and s["energy_j"] <= s["energy_budget_j"]


def test_images_are_taken_at_the_planned_time(episode):
    done = [p for p in episode.tables["plans"] if p["status"] == "executed"]
    assert all(0 <= p["t_image"] - p["start_s"] <= 7 for p in done)
    taken = {(a["sat"], a["target_id"], a["t"]) for a in episode.tables["acquisitions"]}
    assert {(p["sat"], p["target_id"], p["t_image"]) for p in done} == taken


def test_same_seed_same_episode(episode):
    again = MemorySink()
    run_episode(_cfg(), again)
    assert again.tables == episode.tables


def test_hand_made_plan_is_fully_executed():
    env, obs, sink = _env(_cfg(rounds=1))
    path = _spaced(obs["problem"], 200, 4)
    assert len(path) == 4
    env.step(Plan((path,)))
    assert [(p["task_id"], p["status"]) for p in sink.tables["plans"]] == [(x, "executed") for x in path]


def test_empty_plan_takes_no_image():
    env, _, sink = _env(_cfg(rounds=1))
    env.step(Plan.empty(1))
    assert not sink.tables["acquisitions"] and not sink.tables["plans"]


def test_infeasible_plan_is_an_error_before_anything_moves():
    env, obs, _ = _env(_cfg(rounds=1, satellite={"memory_budget": 2.0}))
    with pytest.raises(InfeasiblePlan, match=r"\(12\)"):
        env.step(Plan((_spaced(obs["problem"], 200, 3),)))
    assert env.loop.sim_time == 0.0


def test_failed_task_is_skipped_and_the_plan_goes_on():
    """With a transition time that BSK-RL cannot keep, the second task fails and the third does not."""
    cfg = _cfg(rounds=1)
    slew = cfg.satellite.slew.model_copy(update={"settle_s": 0.0, "margin_s": 0.0})
    env, obs, sink = _env(_cfg(rounds=1, satellite={"slew": slew}))
    env.executor.lead_s = 120.0  # only the plan is optimistic, not the time of the commands
    p = obs["problem"].tasks
    start, u = p.start_s, p.pointing
    first, second = next(
        (a, b) for a in range(len(p)) for b in range(len(p))
        if start[a] > 300 and 20 <= start[b] - start[a] <= 25 and p.target[a] != p.target[b] and np.dot(u[a], u[b]) < np.cos(np.radians(30))
    )
    third = next(c for c in range(len(p)) if start[c] > start[second] + 200 and p.target[c] not in (p.target[first], p.target[second]))
    path = tuple(p.task_id[[first, second, third]])
    env.step(Plan((path,)))
    rows = {r["task_id"]: r for r in sink.tables["plans"]}
    assert [rows[x]["status"] for x in path] == ["executed", "not_executed", "executed"]
    assert rows[path[1]]["reason"] == "not_settled" and rows[path[1]]["t_image"] is None


def test_second_attempt_on_the_same_target_takes_a_new_image():
    """Two commands in a row on one target, in the same window: two images."""
    env, obs, sink = _env(_cfg(rounds=1))
    p = obs["problem"].tasks
    a, b = next((a, b) for a in range(len(p)) for b in range(len(p)) if p.start_s[a] > 300 and p.target[a] == p.target[b] and 80 <= p.start_s[b] - p.start_s[a] <= 110)
    for n in (a, b):  # two plans: within one plan (9) forbids it
        env.executor.load(obs["problem"], Plan(((p.task_id[n],),)), env.problems.target_ids, env.period_s)
    env.loop.advance(env.executor, float(p.start_s[b]) + 60)
    assert [r["status"] for r in sink.tables["plans"]] == ["executed", "executed"]
    assert env.loop.rec.n_acq == 2 and env.loop.rec.n_dup == 1


@pytest.mark.parametrize("flags,missing", [
    ({"round_env": True, "joint_plan": True}, "joint_plan needs features.cells"),
    ({"round_env": True, "cells": True, "ground_reward": True}, "ground_reward needs features.joint_plan"),
    ({"round_env": True, "cells": True, "joint_plan": True, "nonstationarity": True}, "nonstationarity needs features.ground_reward"),
    ({"round_env": True, "cells": True, "emergency": True}, "emergency needs features.joint_plan"),
])
def test_flag_dependencies(flags, missing):
    raw = load_config(SCEN / "minimal_1sat.yaml").model_dump()
    with pytest.raises(ValidationError, match=missing):
        ScenarioConfig.model_validate({**raw, "features": flags})
