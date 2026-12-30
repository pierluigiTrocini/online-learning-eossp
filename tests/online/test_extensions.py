"""Steps D1-D3: delayed feedback, non-stationarity and emergency in the abstract experiments."""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from eosol.core.oracles import GreedyOracle
from eosol.core.outcomes import OutcomeModel
from eosol.core.theta import make_theta
from eosol.online.config import OnlineConfig, load_online_config
from eosol.online.env import TaskDelay
from eosol.online.instance import Instance, same_instance, with_changes
from eosol.online.learners import KnownTheta
from eosol.online.regret import regret_rows
from eosol.online.runner import run_episode, run_experiment, run_seed
from eosol.online.synthetic import generate_instance
from eosol.seeding import SeedManager

BASE = load_online_config(Path(__file__).parents[2] / "configs" / "online" / "synthetic_small.yaml")


def small(n_rounds=12, **kw) -> OnlineConfig:
    raw = BASE.model_dump()
    raw["instance"].update(n_rounds=n_rounds, arrivals_per_round=10)
    return OnlineConfig.model_validate({**raw, **kw})


# --- D1: delay ---------------------------------------------------------------------------


def test_delay_is_uniform_and_depends_only_on_the_task():
    d = TaskDelay(SeedManager(0), 3)
    x = [d(f"s|t|{n}") for n in range(4000)]
    assert set(x) == {0, 1, 2, 3} and np.bincount(x) == pytest.approx([1000] * 4, rel=0.12)
    again = TaskDelay(SeedManager(0, {"policy": 4, "clouds": 5}), 3)
    assert x == [again(f"s|t|{n}") for n in range(4000)]


def test_no_delay_gives_the_results_of_the_minimal_version():
    assert run_seed(small(max_delay_rounds=0), 0, Counter())[0] == run_seed(small(), 0, Counter())[0]


def test_delay_creates_duplicates():
    """With outcomes in flight a served target can be chosen again: worth 0, but it uses resources."""
    now, late = (run_experiment(small(max_delay_rounds=d), [0, 1]).rows for d in (0, 3))
    assert sum(r["n_duplicates"] for r in now) == 0 < sum(r["n_duplicates"] for r in late)


# --- D2: non-stationarity ----------------------------------------------------------------

PIECEWISE = {"theta": "piecewise", "n_changes": 3}
DRIFT = {"theta": "drift", "variation_budget": 0.8}
KNOWN = {"priority_events": [{"t": 5, "cells": [0, 1, 2], "factor": 0.2}], "energy_final_fraction": 0.5}


@pytest.mark.parametrize("change", [PIECEWISE, DRIFT])
def test_scores_of_the_reference_have_zero_regret_with_a_moving_theta(change):
    cfg, seeds = small(nonstationarity={**change, **KNOWN}), SeedManager(0)
    inst = with_changes(generate_instance(cfg.instance, seeds), cfg.nonstationarity)
    model = OutcomeModel(cfg.outcomes, seeds, make_theta(cfg.outcomes, cfg.nonstationarity, seeds, 8, 12))
    a, b = (run_episode(inst, model, KnownTheta(model), GreedyOracle()) for _ in range(2))
    assert all(r["regret"] == r["pseudo_regret"] == 0.0 for r in regret_rows(0, "copy", b, a)) and sum(r.reward for r in a) > 0


def test_theta_does_not_change_the_instance():
    base = generate_instance(small().instance, SeedManager(0))
    for change in (PIECEWISE, DRIFT):
        assert same_instance(with_changes(base, small(nonstationarity=change).nonstationarity), base)


def test_known_changes_enter_the_instance(tmp_path):
    base = generate_instance(small().instance, SeedManager(0))
    inst = with_changes(base, small(nonstationarity=KNOWN).nonstationarity)
    hit = np.isin(inst.targets.cell, [0, 1, 2])
    assert np.array_equal(inst.priority_at(4), base.targets.priority)
    assert np.allclose(inst.priority_at(5)[hit], 0.2 * base.targets.priority[hit]) and np.array_equal(inst.priority_at(5)[~hit], base.targets.priority[~hit])
    assert inst.energy_budget[0, 0] == base.energy_budget[0, 0] and inst.energy_budget[0, -1] == pytest.approx(0.5 * base.energy_budget[0, -1])
    inst.save(tmp_path)
    assert same_instance(Instance.load(tmp_path), inst) and not same_instance(inst, base)


def test_seed_record_of_a_moving_theta():
    _, info = run_seed(small(nonstationarity=PIECEWISE), 0, Counter())
    assert len(info["theta_changes"]) == 3 and info["theta_variation"] > 0
    _, info = run_seed(small(nonstationarity=DRIFT), 0, Counter())
    assert 0 < info["theta_variation"] <= 0.8 + 1e-6


def test_changes_must_fit_the_experiment():
    with pytest.raises(ValidationError):
        small(nonstationarity={"theta": "piecewise", "n_changes": 12})
    with pytest.raises(ValidationError):
        small(nonstationarity={"priority_events": [{"t": 2, "cells": [8], "factor": 2.0}]})
