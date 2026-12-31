"""From a BSK-RL scenario to abstract instances: windows, geometry, requests and budgets.

Only the reset of the simulator is needed: the access windows do not depend on the actions.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from eosol.config.models import ScenarioConfig
from eosol.core.tasks import make_round_tasks
from eosol.online.config import OnlineConfig, StoredInstances
from eosol.online.instance import Instance, InstanceMeta, Targets
from eosol.seeding import SeedManager
from eosol.sim.builder import build_env
from eosol.sim.problem import ProblemBuilder
from eosol.sim.tasks import TaskCatalog


def with_steady_flow(cfg: ScenarioConfig, per_round: int, lifetime_rounds: float) -> ScenarioConfig:
    """``cfg`` with ``per_round`` new requests in every round instead of its own arrivals; the name says so."""
    arrivals = dict(per_round=per_round, lifetime_rounds=lifetime_rounds)
    return ScenarioConfig.model_validate({**cfg.model_dump(), "name": f"{cfg.name}_flow{per_round}", "arrivals": arrivals})


def extract_instance(cfg: ScenarioConfig) -> Instance:
    """Instance of the scenario with seed ``cfg.seed``.

    Priorities and budgets are the base ones: priority events and the loss of E^C stay in the
    config (see :func:`online_config`), so that they are applied once.
    """
    if not cfg.features.cells:
        raise ValueError("the scenario needs features.cells (task catalogue)")
    seeds = SeedManager(cfg.seed)
    built = build_env(cfg, seeds)
    try:
        built.env.reset(seed=seeds.bsk_seed)
        catalog = TaskCatalog(cfg, built)
        sats = ProblemBuilder(cfg, built).satellites
        names, ids = [s.name for s in sats], [x.target_id for x in built.targets]
        sat_index, target_index = ({x: n for n, x in enumerate(v)} for v in (names, ids))
        rounds = []
        for t in range(1, cfg.horizon.n_rounds + 1):
            tasks = catalog.tasks_of_round(t)  # arrived requests; which are served depends on the learner
            rounds.append(make_round_tasks(
                names, ids, [sat_index[p.sat] for p in tasks], [target_index[p.target_id] for p in tasks], [p.start_s for p in tasks],
                [p.duration_s for p in tasks], [p.off_nadir_deg for p in tasks], [p.pointing for p in tasks],
            ))
    finally:
        built.env.close()
    shape = (len(sats), cfg.horizon.n_rounds)
    return Instance(
        meta=InstanceMeta(cfg.name, "bsk_rl", cfg.seed, cfg.horizon.n_rounds, built.round_period_s, cfg.cells.n_classes, cfg.discretization.delta_s, "J2000"),
        satellites=sats,
        memory_budget=np.full(shape, cfg.satellite.memory_budget),
        energy_budget=np.full(shape, cfg.satellite.energy_budget),
        targets=Targets(
            tuple(ids), np.array([x.cell_id for x in built.targets], dtype=int), np.array([x.priority for x in built.targets], dtype=float),
            np.array([x.arrival_s for x in built.targets], dtype=float),
            np.array([np.inf if x.deadline_s is None else x.deadline_s for x in built.targets], dtype=float),
        ),
        rounds=tuple(rounds),
    ).validate()


def online_config(cfg: ScenarioConfig, folder: str | Path, seeds: range, **fields) -> OnlineConfig:
    """Abstract experiment on the instances of ``folder``, with the stochastic model of the scenario.

    Outcomes, non-stationarity, emergency rounds and δ_max are those of the scenario: same seed
    and same task id give the same Z and ξ in both levels. ``fields`` overrides the rest.
    """
    f = cfg.features
    return OnlineConfig(**{
        "name": cfg.name, "n_seeds": len(seeds), "first_seed": seeds.start,
        "instance": StoredInstances(folder=Path(folder), n_rounds=cfg.horizon.n_rounds, n_classes=cfg.cells.n_classes),
        "outcomes": cfg.outcomes, "max_delay_rounds": cfg.ground.max_delay_rounds,
        "nonstationarity": cfg.nonstationarity if f.nonstationarity else None, "emergency": cfg.emergency if f.emergency else None, **fields,
    })
