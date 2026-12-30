"""Step C4 (R5): non-stationary θ, priority events, loss of the energy budget."""

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from eosol.config import load_config
from eosol.config.models import NonStationarity, Outcomes, PriorityEvent, ScenarioConfig
from eosol.core.events import energy_fraction, priority_at
from eosol.core.theta import make_theta
from eosol.logging.events import MemorySink
from eosol.seeding import SeedManager
from eosol.sim.episode import run_episode

SCEN = Path(__file__).parents[1] / "configs" / "scenarios"
K, H = 12, 60


def _path(change, seed=0):
    process = make_theta(Outcomes(), change, SeedManager(seed), K, H)
    return np.stack([process.theta(t) for t in range(1, H + 1)])


@pytest.mark.parametrize("n_changes", [0, 1, 5, H - 1])
def test_piecewise_has_exactly_L_changes(n_changes):
    x = _path(NonStationarity(theta="piecewise", n_changes=n_changes))
    assert (np.abs(np.diff(x, axis=0)).max(axis=1) > 0).sum() == n_changes


@pytest.mark.parametrize("budget", [0.05, 0.5, 2.0, 1e6])
def test_drift_respects_the_variation_budget(budget):
    for seed in range(5):
        x = _path(NonStationarity(theta="drift", variation_budget=budget), seed)
        total = np.abs(np.diff(x, axis=0)).max(axis=1).sum()
        assert total <= budget * (1 + 1e-9) and x.min() >= 0 and x.max() <= 1 and total > 0
        if budget <= 0.5:
            assert total == pytest.approx(budget)  # the walk alone would vary more


def test_every_mode_starts_from_the_same_theta():
    first = _path(None)[0]
    assert np.array_equal(_path(None)[-1], first)
    for mode in ("piecewise", "drift"):
        assert np.array_equal(_path(NonStationarity(theta=mode))[0], first)


def test_theta_path_depends_only_on_its_own_stream():
    change = NonStationarity(theta="drift")
    other = SeedManager(0, {"policy": 5, "clouds": 6, "targets": 7, "priorities": 8})
    assert np.array_equal(_path(change), np.stack([make_theta(Outcomes(), change, other, K, H).theta(t) for t in range(1, H + 1)]))


def test_priority_events():
    rho, cell = np.array([0.2, 0.8, 0.5]), np.array([0, 0, 1])
    change = NonStationarity(priority_events=[PriorityEvent(t=3, n_rounds=2, cells=[0], factor=2.0), PriorityEvent(t=4, factor=0.5)])
    seen = [priority_at(rho, cell, change, t).tolist() for t in range(1, 6)]
    assert seen[:2] == [[0.2, 0.8, 0.5]] * 2
    assert seen[2] == [0.4, 1.0, 0.5]  # never above 1
    assert seen[3] == [0.2, 0.8, 0.25] and seen[4] == [0.1, 0.4, 0.25]
    assert rho.tolist() == [0.2, 0.8, 0.5]


def test_energy_fraction():
    linear = NonStationarity(energy_final_fraction=0.6)
    assert [energy_fraction(linear, t, 5) for t in (1, 3, 5)] == pytest.approx([1.0, 0.8, 0.6])
    step = NonStationarity(energy_final_fraction=0.6, energy_shape="step", energy_step_round=3)
    assert [energy_fraction(step, t, 5) for t in (1, 2, 3, 5)] == [1.0, 1.0, 0.6, 0.6]
    assert energy_fraction(None, 3, 5) == 1.0


@pytest.mark.parametrize("change", [
    {"theta": "piecewise", "n_changes": 99},
    {"priority_events": [{"t": 99, "factor": 2.0}]},
    {"priority_events": [{"t": 1, "factor": 2.0, "cells": [72]}]},
    {"energy_shape": "step"},
])
def test_inconsistent_changes_are_rejected(change):
    raw = load_config(SCEN / "walker_4sat_full.yaml").model_dump()
    with pytest.raises(ValidationError):
        ScenarioConfig.model_validate({**raw, "nonstationarity": change})


def test_episode_logs_theta_and_uses_the_current_values():
    cfg = load_config(SCEN / "minimal_1sat.yaml").model_dump()
    cfg["horizon"]["n_rounds"] = 3
    cfg["cells"]["targets_per_cell"] = 20
    cfg["satellite"]["energy_budget"] = 2500.0
    cfg["features"].update(joint_plan=True, ground_reward=True, nonstationarity=True)
    cfg["nonstationarity"] = dict(theta="piecewise", n_changes=1, energy_final_fraction=0.5, priority_events=[dict(t=2, factor=0.0)])
    sink = MemorySink()
    run_episode(ScenarioConfig.model_validate(cfg), sink)
    theta = [r["theta"] for r in sink.tables["theta"]]
    assert len(theta) == 3 and all(len(x) == 72 for x in theta) and theta[0] != theta[2]
    rounds = sink.tables["rounds"]
    assert [r["planned"][0]["energy_budget_j"] for r in rounds] == [2500.0, 1875.0, 1250.0]
    assert all(s["energy_j"] <= s["energy_budget_j"] for r in rounds for s in r["planned"])
    assert rounds[0]["n_planned"] > 0 and [r["n_planned"] for r in rounds[1:]] == [0, 0]  # ρ = 0 is worth nothing
