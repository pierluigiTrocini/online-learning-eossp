"""Step D7: request flow per round, extraction of abstract instances and physical validation."""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from eosol.bridge.extract import extract_instance, online_config, with_steady_flow
from eosol.bridge.validate import validate_plans
from eosol.config import load_config
from eosol.config.models import Arrivals, Cells, ScenarioConfig
from eosol.core.cells import CellGrid, generate_requests
from eosol.core.tasks import target_of
from eosol.online.config import load_online_config
from eosol.online.instance import Instance, same_instance
from eosol.online.runner import replay_learner, run_experiment, run_seed
from eosol.seeding import SeedManager
from eosol.sim.builder import build_env
from eosol.sim.tasks import TaskCatalog

SCENARIOS = Path(__file__).parents[1] / "configs" / "scenarios"


def scenario(name="walker_4sat_full", rounds=3, **sections) -> ScenarioConfig:
    raw = load_config(SCENARIOS / f"{name}.yaml").model_dump()
    raw["horizon"]["n_rounds"] = rounds
    raw["nonstationarity"] = dict(theta="piecewise", n_changes=1, priority_events=[dict(t=2, cells=[12, 13, 14, 15, 16, 17], factor=0.5)], energy_final_fraction=0.8)
    raw["emergency"] = dict(rounds=[2], urgent_share=0.3)
    return ScenarioConfig.model_validate({**raw, **sections})


@pytest.fixture(scope="module")
def extracted(tmp_path_factory):
    """Scenario, folder and instance of seed 0."""
    cfg, folder = scenario(), tmp_path_factory.mktemp("instances")
    inst = extract_instance(cfg)
    inst.save(folder / "seed000")
    return cfg, folder, inst


# --- request flow ------------------------------------------------------------------------


def test_steady_flow():
    cells, period = Cells(gamma_deg=30, targets_per_cell=1), 5600.0
    flow = Arrivals(per_round=40, lifetime_rounds=5)
    a = generate_requests(cells, flow, SeedManager(0), 10, period)
    assert len(a) == 40 * 5 + 40 * 9 and len({x.target_id for x in a}) == len(a)
    per_round = Counter(int(x.arrival_s // period) for x in a if x.arrival_s > 0)
    assert per_round == {t: 40 for t in range(9)} and sum(x.arrival_s == 0 for x in a) == 200
    grid = CellGrid(30)
    assert all(grid.cell_of(x.lat_deg, x.lon_deg) == x.cell_id for x in a) and len({x.cell_id for x in a}) > 60
    assert all(x.deadline_s > x.arrival_s for x in a)
    b = generate_requests(cells, flow, SeedManager(0, {"priorities": 9, "policy": 3}), 10, period)
    strip = lambda v: [(x.target_id, x.lat_deg, x.lon_deg, x.arrival_s, x.deadline_s) for x in v]  # noqa: E731
    assert strip(a) == strip(b) and [x.priority for x in a] != [x.priority for x in b]


@pytest.mark.parametrize("bad", [dict(per_round=5), dict(per_round=5, lifetime_rounds=3, initial_fraction=0.5)])
def test_steady_flow_is_checked(bad):
    with pytest.raises(ValidationError):
        Arrivals(**bad)


def test_extraction_with_the_steady_flow():
    inst = extract_instance(scenario(rounds=2, arrivals=dict(per_round=150, lifetime_rounds=4)))
    assert len(inst.targets) == 150 * 5 and np.isfinite(inst.targets.deadline_s).all() and all(len(p) for p in inst.rounds)


def test_steady_flow_replaces_the_arrivals_only():
    cfg = load_config(SCENARIOS / "skysat_dev_6sat.yaml")
    flow = with_steady_flow(cfg, 400, 10)
    assert (flow.name, flow.arrivals) == ("skysat_dev_6sat_flow400", Arrivals(per_round=400, lifetime_rounds=10))
    assert flow.model_copy(update=dict(name=cfg.name, arrivals=cfg.arrivals)) == cfg


# --- extraction --------------------------------------------------------------------------


def test_instance_matches_the_catalogue(extracted):
    cfg, folder, inst = extracted
    seeds = SeedManager(cfg.seed)
    built = build_env(cfg, seeds)
    built.env.reset(seed=seeds.bsk_seed)
    catalog = TaskCatalog(cfg, built)
    built.env.close()
    for t, p in enumerate(inst.rounds, start=1):
        tasks = catalog.tasks_of_round(t)
        assert [x.task_id for x in tasks] == p.task_id.tolist() and len(p) > 0
        assert np.array_equal(np.array([x.pointing for x in tasks]), p.pointing)
        assert [x.cell_id for x in tasks] == inst.targets.cell[p.target].tolist()
    assert (inst.meta.source, inst.meta.frame, inst.meta.n_classes) == ("bsk_rl", "J2000", 72)
    assert np.array_equal(inst.targets.priority, [x.priority for x in built.targets])  # base values, without the event
    assert (inst.energy_budget == cfg.satellite.energy_budget).all()
    assert same_instance(Instance.load(folder / "seed000"), inst)


def test_extracted_instance_runs_in_the_runner(extracted, tmp_path):
    cfg, folder, _ = extracted
    online = online_config(cfg, folder, range(1), learners=[{"kind": "thompson", "label": "ts", "window": 8}, {"kind": "random"}])
    assert (online.outcomes, online.nonstationarity, online.emergency) == (cfg.outcomes, cfg.nonstationarity, cfg.emergency)
    res = run_experiment(online, [0])
    assert len(res.rows) == 9 and [r["controlled"] for r in res.rows[:3]] == [True, False, True] and res.rows[0]["reward"] > 0
    (tmp_path / "e.yaml").write_text(__import__("yaml").safe_dump(online.model_dump(mode="json")))
    assert load_online_config(tmp_path / "e.yaml") == online


def test_abstract_plans_respect_the_targets_in_flight(extracted):
    """The plans handed to the simulator follow the same availability as its own problems."""
    cfg, folder, _ = extracted
    history, free_from = [], {}
    online = online_config(cfg, folder, range(1))
    world, _ = replay_learner(online, 0, "known_theta", lambda problem, plan, controlled: history.append((problem.t, plan.task_ids)))
    assert not online.allow_in_flight and world.delay.max_delay == cfg.ground.max_delay_rounds
    for t, ids in history:
        for x in ids:
            assert free_from.get(target_of(x), 0) <= t
            free_from[target_of(x)] = t + world.delay(x) + 1
    assert len(free_from) > 20


def test_wrong_folder_is_refused(extracted):
    cfg, folder, _ = extracted
    online = online_config(cfg, folder, range(1))
    with pytest.raises(ValueError, match="stored instance"):
        run_seed(online.model_copy(update={"instance": online.instance.model_copy(update={"n_rounds": 4}), "nonstationarity": None, "emergency": None}), 0, Counter())


# --- physical validation -----------------------------------------------------------------


def test_abstract_plans_run_in_bsk_rl(extracted):
    """Every plan is accepted by the simulator, imposed ones included, and nothing is invented."""
    cfg, folder, _ = extracted
    out = validate_plans(cfg, online_config(cfg, folder, range(1)), "known_theta")
    assert out["n_rounds"] == out["n_rounds_simulated"] == 3 and out["n_planned"] > 20
    assert 0 < out["n_executed"] <= out["n_planned"] and out["n_executed"] + sum(out["not_executed"].values()) == out["n_planned"]
    assert 0 < out["reward_executed"] and (out["n_executed"] < out["n_planned"] or out["reward_executed"] == pytest.approx(out["reward_abstract"]))
    print(out)  # the acceptance threshold is not decided here


def test_validation_needs_the_same_changes(extracted):
    cfg, folder, _ = extracted
    with pytest.raises(ValueError, match="different priority events"):
        validate_plans(cfg, online_config(cfg, folder, range(1), nonstationarity=None), "known_theta")


def test_only_the_bridge_knows_both_levels():
    src = Path(__file__).parents[1] / "src" / "eosol"
    text = lambda d: "".join(f.read_text() for f in (src / d).rglob("*.py"))  # noqa: E731
    assert "eosol.online" not in "".join(line for line in text("sim").splitlines() if "import" in line)
    assert "eosol.sim" not in "".join(line for line in text("online").splitlines() if "import" in line)
    core = [line for line in text("core").splitlines() if "import" in line]
    assert core and not any(f"eosol.{d}" in line for line in core for d in ("online", "sim", "bridge"))
    assert "import" in text("bridge") and "eosol.sim" in text("bridge") and "eosol.online" in text("bridge")
