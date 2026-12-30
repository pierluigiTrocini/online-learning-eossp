"""Step 2: configuration validation, seed manager (A17), cells and orbits."""

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from eosol.config import load_config
from eosol.seeding import SeedManager
from eosol.sim.cells import CellGrid, generate_targets
from eosol.sim.orbits import constellation_orbits, round_period_s

SCEN = Path(__file__).parents[1] / "configs" / "scenarios"


@pytest.mark.parametrize("name", ["minimal_1sat", "walker_4sat", "walker_4sat_full", "skysat_dev_6sat", "skysat_ref_13sat"])
def test_scenarios_validate(name):
    cfg = load_config(SCEN / f"{name}.yaml")
    assert cfg.name == name
    on = {f for f, v in cfg.features.model_dump().items() if v}
    assert on == {"walker_4sat": set(), "walker_4sat_full": {"round_env", "cells", "joint_plan", "ground_reward", "nonstationarity", "emergency"}}.get(name, {"round_env", "cells"})


def test_override_seed():
    assert load_config(SCEN / "walker_4sat.yaml", seed=7).seed == 7


def test_unknown_key_rejected(tmp_path):
    text = (SCEN / "minimal_1sat.yaml").read_text() + "\nunknown_key: 1\n"
    (tmp_path / "bad.yaml").write_text(text)
    with pytest.raises(ValidationError):
        load_config(tmp_path / "bad.yaml")


def test_gamma_must_divide(tmp_path):
    text = (SCEN / "minimal_1sat.yaml").read_text().replace("gamma_deg: 30", "gamma_deg: 7")
    (tmp_path / "bad.yaml").write_text(text)
    with pytest.raises(ValidationError):
        load_config(tmp_path / "bad.yaml")


def test_streams_reproducible_and_independent():
    a, b = SeedManager(0), SeedManager(0)
    assert a.generator("clouds").uniform() == b.generator("clouds").uniform()
    assert a.stream_seed("clouds") != a.stream_seed("noise")
    assert SeedManager(1).stream_seed("clouds") != a.stream_seed("clouds")


def test_policy_override_leaves_other_streams():
    base, other = SeedManager(0), SeedManager(0, overrides={"policy": 123})
    assert base.stream_seed("policy") != other.stream_seed("policy")
    for s in ("orbits", "targets", "clouds", "noise", "priorities", "bsk"):
        assert base.stream_seed(s) == other.stream_seed(s)


def test_uniform_for_order_independent():
    """(A17): the outcome of a task depends only on seed and key, not on call order."""
    sm1, sm2 = SeedManager(0), SeedManager(0)
    keys = [("sat0", f"tgt-{i}", i % 3) for i in range(50)]
    u1 = {k: sm1.uniform_for("clouds", k) for k in keys}
    u2 = {k: sm2.uniform_for("clouds", k) for k in reversed(keys)}
    assert u1 == u2
    vals = np.array(list(u1.values()))
    assert ((vals >= 0) & (vals < 1)).all()
    assert sm1.uniform_for("clouds", keys[0]) != sm1.uniform_for("noise", keys[0])


def test_cell_grid_K_72():
    grid = CellGrid(30)
    assert grid.K == 72
    assert grid.cell_of(-90, -180) == 0 and grid.cell_of(89.9, 179.9) == 71


def test_targets_stable_and_inside_cells():
    cfg = load_config(SCEN / "walker_4sat.yaml")
    sm = SeedManager(0)
    t1 = generate_targets(cfg.cells, sm.fresh_generator("targets"), sm.fresh_generator("priorities"))
    t2 = generate_targets(cfg.cells, sm.fresh_generator("targets"), sm.fresh_generator("priorities"))
    assert t1 == t2 and len(t1) == 72 * 5
    assert len({t.target_id for t in t1}) == len(t1)
    grid = CellGrid(30)
    assert all(grid.cell_of(t.lat_deg, t.lon_deg) == t.cell_id for t in t1)


def test_walker_orbits():
    cfg = load_config(SCEN / "walker_4sat.yaml")
    orbits = constellation_orbits(cfg)
    assert [o.raan_deg for o in orbits] == [0, 0, 180, 180]
    # in-plane spacing 180°, inter-plane phase F·360/T = 90°
    assert [o.f_deg for o in orbits] == [0, 180, 90, 270]
    assert 5600 < round_period_s(cfg) < 5700  # ~94.6 min at 500 km
