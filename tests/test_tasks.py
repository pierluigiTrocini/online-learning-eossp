"""Step A3 (plan 01, R2): cells, request arrivals and task catalogue."""

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from eosol.config import load_config
from eosol.config.models import Arrivals, Illumination, ScenarioConfig
from eosol.core.cells import CellGrid, generate_targets, with_arrivals
from eosol.logging.events import MemorySink
from eosol.seeding import SeedManager
from eosol.sim.builder import build_env
from eosol.sim.episode import run_episode
from eosol.sim.sun import days_since_j2000, sun_elevation_deg
from eosol.sim.tasks import TaskCatalog, _inertial_to_fixed, start_times

SCEN = Path(__file__).parents[1] / "configs" / "scenarios"
T = 3


def _cfg(targets_per_cell=20, arrivals=None, rounds=T, cells=True):
    cfg = load_config(SCEN / "minimal_1sat.yaml")
    return cfg.model_copy(update={
        "horizon": cfg.horizon.model_copy(update={"n_rounds": rounds}),
        "cells": cfg.cells.model_copy(update={"targets_per_cell": targets_per_cell}),
        "arrivals": Arrivals(**(arrivals or {})),
        "features": cfg.features.model_copy(update={"cells": cells}),
    })


def _build(cfg):
    seeds = SeedManager(cfg.seed)
    built = build_env(cfg, seeds)
    built.env.reset(seed=seeds.bsk_seed)
    return built, TaskCatalog(cfg, built)


@pytest.fixture(scope="module")
def static():
    """All targets available from round 1, no deadline."""
    built, cat = _build(_cfg())
    yield built, cat
    built.env.close()


@pytest.fixture(scope="module")
def flow():
    built, cat = _build(_cfg(arrivals=dict(initial_fraction=0.3, lifetime_rounds=1.5)))
    yield built, cat
    built.env.close()


def _all(cat):
    return [p for t in range(1, T + 1) for p in cat.tasks_of_round(t)]


def _windows(built):
    return {
        (s.name, o["object"].name, o["window"]): o["r_LP_P"]
        for s in built.env.satellites for o in s.opportunities if o["type"] == "target"
    }


def _elevation(cfg, built, target_id, t):
    g = built.target_by_id[target_id]
    return sun_elevation_deg(g.lat_deg, g.lon_deg, days_since_j2000(cfg.simulation.epoch_utc, t))


def test_start_times():
    assert start_times(100.0, 135.0, 10, 10).tolist() == [100, 110, 120]
    assert start_times(100.2, 131.0, 10, 10).tolist() == [101, 111, 121]
    assert start_times(100.2, 130.999, 10, 10).tolist() == [101, 111]
    assert start_times(100.2, 110.9, 10, 10).tolist() == []


def test_ids_are_stable_and_unique(static):
    ids = [p.task_id for p in _all(static[1])]
    assert len(ids) == len(set(ids)) > 100
    built, again = _build(_cfg())
    assert _all(again) == _all(static[1])
    built.env.close()


@pytest.mark.parametrize("min_sun", [10.0, -90.0])
def test_rounds_partition_the_discretized_windows(static, min_sun):
    """No task lost or repeated: plain-loop discretization (A1) of every window, split by round.

    skysat8 crosses the round boundaries at night, so windows across two rounds only yield
    tasks without the illumination filter (-90°).
    """
    built = static[0]
    cfg = _cfg().model_copy(update={"illumination": Illumination(min_sun_elev_deg=min_sun)})
    period, cat = built.round_period_s, TaskCatalog(cfg, built)
    expected, across = set(), 0
    for sat, tgt, (w0, w1) in _windows(built):
        s, rounds = math.ceil(round(w0, 3)), set()
        while s + 10 <= round(w1, 3) and s < T * period:
            if _elevation(cfg, built, tgt, s) >= min_sun:
                expected.add((sat, tgt, s, int(s // period) + 1))
                rounds.add(int(s // period) + 1)
            s += 10
        across += len(rounds) > 1
    assert {(p.sat, p.target_id, p.start_s, p.t) for p in _all(cat)} == expected
    assert (across > 0) == (min_sun == -90.0)
    for p in _all(cat):
        assert (p.t - 1) * period <= p.start_s < p.t * period
    assert cat.tasks_of_round(0) == cat.tasks_of_round(T + 1) == []


def test_tasks_are_feasible(static):
    """Visible for the whole observation, target in daylight, consistent geometry."""
    built, cat = static
    sat = built.env.satellites[0]
    r_fixed, r_inertial = sat.trajectory.r_BP_P, sat.trajectory.r_BN_N
    min_elev = sat.sat_args["imageTargetMinimumElevation"]
    pos = {tgt: r for (_, tgt, _), r in _windows(built).items()}
    for p in _all(cat):
        for t in (p.start_s, p.start_s + p.duration_s):
            los = r_fixed(t) - pos[p.target_id]
            elev = math.asin(los @ pos[p.target_id] / np.linalg.norm(los) / np.linalg.norm(pos[p.target_id]))
            assert elev >= min_elev - 1e-4
        assert _elevation(_cfg(), built, p.target_id, p.start_s) >= 10 - 1e-9
        assert 0 <= p.off_nadir_deg <= 45.1  # BSK-RL limits the elevation, not φ: small excess
        r, u = r_inertial(p.start_s), np.array(p.pointing)
        assert np.linalg.norm(u) == pytest.approx(1, abs=1e-6)
        assert math.degrees(math.acos(-u @ r / np.linalg.norm(r))) == pytest.approx(p.off_nadir_deg, abs=1e-2)


def test_inertial_to_fixed_rotation(static):
    """The rotation used for the pointing maps the inertial position to the Earth-fixed one."""
    traj = static[0].env.satellites[0].trajectory
    t = np.arange(0, 16000, 97)
    err = np.einsum("nij,nj->ni", _inertial_to_fixed(traj, t), traj.r_BN_N(t)) - traj.r_BP_P(t)
    assert np.linalg.norm(err, axis=1).max() < 5.0  # metres


def test_cells(static):
    built, cat = static
    grid = CellGrid(30)
    assert grid.K == 72
    for p in _all(cat):
        g = built.target_by_id[p.target_id]
        assert p.cell_id == g.cell_id == grid.cell_of(g.lat_deg, g.lon_deg)


def test_arrivals_and_deadlines(static, flow):
    """(A4): the flow catalogue is the static one restricted to a_i ≤ (t−1)Π and t_p + d_p ≤ b_i."""
    built, cat = flow
    g, period = built.target_by_id, built.round_period_s
    expected = {
        p.task_id for p in _all(static[1])
        if g[p.target_id].arrival_s <= (p.t - 1) * period and p.start_s + p.duration_s <= g[p.target_id].deadline_s
    }
    got = {p.task_id for p in _all(cat)}
    assert got == expected and 0 < len(got) < len(_all(static[1]))


def test_served_targets_are_hidden(static):
    _, cat = static
    tasks = cat.tasks_of_round(1)
    gone = tasks[0].target_id
    assert cat.tasks_of_round(1, served={gone}) == [p for p in tasks if p.target_id != gone]


def test_arrival_stream_is_independent():
    cfg = _cfg(arrivals=dict(initial_fraction=0.3))

    def gen(overrides=None, n=20):
        s = SeedManager(0, overrides)
        c = cfg.cells.model_copy(update={"targets_per_cell": n})
        tg = generate_targets(c, s.fresh_generator("targets"), s.fresh_generator("priorities"))
        return with_arrivals(tg, cfg.arrivals, s, T, 5615.0)

    a, b = gen(), gen({"arrivals": 1})
    assert [(x.target_id, x.lat_deg, x.lon_deg, x.priority) for x in a] == [(x.target_id, x.lat_deg, x.lon_deg, x.priority) for x in b]
    assert [x.arrival_s for x in a] != [x.arrival_s for x in b]
    small = {x.target_id: x.arrival_s for x in gen(n=2)}  # a_i does not depend on the other targets
    assert small == {x.target_id: x.arrival_s for x in a if x.target_id in small}
    assert np.mean([x.arrival_s == 0 for x in a]) == pytest.approx(0.3, abs=0.04)
    assert all(0 <= x.arrival_s < T * 5615.0 and x.deadline_s is None for x in a)


def test_catalogue_does_not_change_the_episode():
    """Flag on and off: same physical events; the log has the tasks of each round."""
    on, off = MemorySink(), MemorySink()
    run_episode(_cfg(2, rounds=2), on)
    run_episode(_cfg(2, rounds=2, cells=False), off)
    for table in ("targets", "states", "actions", "acquisitions", "outcomes", "rounds"):
        assert on.tables[table] == off.tables[table], table
    assert off.tables["tasks"] == []
    assert {r["t"] for r in on.tables["tasks"]} == {1, 2}


def test_invalid_configurations():
    raw = load_config(SCEN / "minimal_1sat.yaml").model_dump(mode="json")
    with pytest.raises(ValidationError, match="needs features.round_env"):
        ScenarioConfig.model_validate({**raw, "features": {"cells": True}})
    with pytest.raises(ValidationError, match="whole number"):
        ScenarioConfig.model_validate({**raw, "discretization": {"delta_s": 2.5}})


def test_core_does_not_need_bsk_rl():
    code = "import sys; sys.modules['bsk_rl'] = sys.modules['Basilisk'] = None; import eosol.core.cells"
    subprocess.run([sys.executable, "-c", code], check=True)
