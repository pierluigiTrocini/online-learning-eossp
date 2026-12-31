"""Step M6.0: the scenario that shows the learning."""

from pathlib import Path

import numpy as np

from eosol.config import load_config
from eosol.core.emergency import EmergencyChannel
from eosol.policies.plans import check_policy
from eosol.seeding import SeedManager
from eosol.sim.episode import make_outcomes

SCEN = Path(__file__).parents[1] / "configs" / "scenarios"


def test_one_change_in_the_middle():
    cfg = load_config(SCEN / "skysat_learning_6sat.yaml")
    seeds, h = SeedManager(cfg.seed), cfg.horizon.n_rounds
    theta = make_outcomes(cfg, seeds).theta
    assert [t for t in range(2, h + 1) if not np.array_equal(theta.theta(t), theta.theta(t - 1))] == [21] and h == 40
    assert sorted(EmergencyChannel(cfg.emergency, seeds, h).rounds) == [20, 24, 35, 36]
    check_policy("known_theta", cfg)


def test_the_satellites_are_those_of_the_development_scenario():
    a, b = (load_config(SCEN / f"{n}.yaml") for n in ("skysat_learning_6sat", "skysat_dev_6sat"))
    assert a.constellation == b.constellation and a.ground == b.ground and a.cells.gamma_deg == b.cells.gamma_deg
    assert a.satellite.model_copy(update={"memory_budget": 10}) == b.satellite
