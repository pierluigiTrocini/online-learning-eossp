"""Translate a :class:`ScenarioConfig` into a BSK-RL ``ConstellationTasking`` environment."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from Basilisk.utilities import orbitalMotion
from bsk_rl import ConstellationTasking, data

from eosol.config.models import ScenarioConfig
from eosol.core.cells import TargetSpec, generate_targets, with_arrivals
from eosol.geometry import min_elevation_for_off_nadir
from eosol.seeding import SeedManager
from eosol.sim.orbits import OrbitElements, constellation_orbits, round_period_s
from eosol.sim.satellites import image_tolerance_s, make_satellite_class
from eosol.sim.scenario import FixedTargets, NoReward

# BSK-RL warns at every command that names its target instead of an index: expected with joint plans
logging.getLogger("bsk_rl.act.discrete_actions").addFilter(lambda r: "is not an integer" not in r.getMessage())

_UNIMPLEMENTED_FEATURES = ("ground_reward", "nonstationarity", "emergency")


@dataclass
class BuiltScenario:
    """The BSK-RL environment plus the eosol-side data it was built from."""

    env: ConstellationTasking
    orbits: list[OrbitElements]
    targets: list[TargetSpec]
    round_period_s: float
    time_limit_s: float
    target_by_id: dict[str, TargetSpec] = field(init=False)

    def __post_init__(self) -> None:
        self.target_by_id = {t.target_id: t for t in self.targets}


def _classic_elements(o: OrbitElements) -> orbitalMotion.ClassicElements:
    oe = orbitalMotion.ClassicElements()
    oe.a, oe.e = o.a_m, o.e
    oe.i, oe.Omega = np.radians(o.i_deg), np.radians(o.raan_deg)
    oe.omega, oe.f = np.radians(o.argp_deg), np.radians(o.f_deg)
    return oe


def _sat_args(cfg: ScenarioConfig, o: OrbitElements, battery_capacity_ws: float) -> dict:
    """Constant sat_args: every value BSK-RL would draw at random is fixed here."""
    s = cfg.satellite
    args = dict(
        oe=_classic_elements(o),
        imageTargetMinimumElevation=min_elevation_for_off_nadir(s.max_off_nadir_deg, o.altitude_m),
        storedCharge_Init=s.initial_battery_fraction * battery_capacity_ws,
        sigma_init=np.zeros(3),
        omega_init=np.zeros(3),
        wheelSpeeds=np.zeros(3),
    )
    if cfg.features.joint_plan:
        args["timeToleranceLower"], args["timeToleranceUpper"] = image_tolerance_s(s.observation_s)
    args.update(s.bsk_sat_args)
    return args


def build_env(cfg: ScenarioConfig, seeds: SeedManager, vizard_dir: str | Path | None = None) -> BuiltScenario:
    """Build the BSK-RL environment. ``features.round_env`` (R1) and
    ``features.cells`` (R2) only change how it is run and what is exposed.

    Args:
        cfg: Validated scenario.
        seeds: Seed manager; ``targets``, ``priorities`` and ``arrivals`` streams generate the targets.
        vizard_dir: Folder for Vizard files, or ``None`` to disable them.
    """
    on = [f for f in _UNIMPLEMENTED_FEATURES if getattr(cfg.features, f)]
    if on:
        raise NotImplementedError(f"features not implemented yet: {on}")

    orbits = constellation_orbits(cfg)
    targets = generate_targets(cfg.cells, seeds.fresh_generator("targets"), seeds.fresh_generator("priorities"))
    period = round_period_s(cfg)
    targets = with_arrivals(targets, cfg.arrivals, seeds, cfg.horizon.n_rounds, period)
    sat_cls = make_satellite_class(cfg.satellite.n_ahead_image, timed=cfg.features.joint_plan)
    battery_capacity = float(cfg.satellite.bsk_sat_args.get("batteryStorageCapacity", sat_cls.default_sat_args()["batteryStorageCapacity"]))
    satellites = [sat_cls(name=o.name, sat_args=_sat_args(cfg, o, battery_capacity)) for o in orbits]

    world_args = dict(
        utc_init=cfg.simulation.epoch_utc,
        groundStationsData=[
            dict(name=g.name, lat=g.lat_deg, long=g.lon_deg, elev=g.altitude_m) for g in cfg.ground.stations
        ],
        gsMinimumElevation=np.radians(cfg.ground.min_elev_deg),
    )
    time_limit = cfg.horizon.n_rounds * period
    env = ConstellationTasking(
        satellites=satellites,
        scenario=FixedTargets(targets),
        # native control reward for the demo policies; with joint plans the reward is on the ground
        rewarder=NoReward() if cfg.features.joint_plan else data.UniqueImageReward(),
        world_args=world_args,
        sim_rate=cfg.simulation.sim_rate_s,
        max_step_duration=cfg.simulation.state_dt_s,
        time_limit=time_limit,
        vizard_dir=str(vizard_dir) if vizard_dir is not None else None,
        log_level="WARNING",
    )
    return BuiltScenario(env=env, orbits=orbits, targets=targets, round_period_s=period, time_limit_s=time_limit)
