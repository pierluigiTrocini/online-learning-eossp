"""Synthetic instances: simplified but consistent geometry (plan 03, §4.3).

A satellite flies over a plane at altitude h with ground speed v. For a target passed at time
τ, at distance y from the ground track, the vector to the target at time t is

    los(t) = (v·(τ − t), y, h),   pointing = los / |los|,   φ = arccos(h / |los|).

Window, off-nadir angle and pointing all come from it. The frame moves with the satellite and
ignores the rotation of the orbital plane (``frame: local_flat``).
"""

from __future__ import annotations

import numpy as np

from eosol.core.platform import SatelliteParams
from eosol.core.tasks import make_round_tasks, start_times
from eosol.online.config import SyntheticInstance
from eosol.online.instance import Instance, InstanceMeta, Targets
from eosol.seeding import SeedManager


def _requests(cfg: SyntheticInstance, seeds: SeedManager) -> Targets:
    """Request flow in steady state from round 1.

    ``arrivals_per_round · lifetime_rounds`` requests exist at the start, with uniform residual
    lifetime: the number expected at any later round if none is served. Then the same number
    arrives inside every round, hence is available from the next one (A4).
    """
    period, life = cfg.period_s, cfg.lifetime_rounds * cfg.period_s
    n0, n = round(cfg.arrivals_per_round * cfg.lifetime_rounds), cfg.arrivals_per_round * (cfg.n_rounds - 1)
    rng = seeds.fresh_generator("arrivals")
    residual = rng.uniform(0.0, life, n0)
    rounds = np.repeat(np.arange(cfg.n_rounds - 1), cfg.arrivals_per_round)
    later = np.sort((rounds + rng.uniform(size=n)) * period)
    arrival, deadline = np.r_[np.zeros(n0), later], np.r_[residual, later + life]
    size = n0 + n
    return Targets(
        target_id=tuple(f"t{i:05d}" for i in range(size)),
        cell=seeds.fresh_generator("targets").integers(cfg.n_classes, size=size),
        priority=seeds.fresh_generator("priorities").uniform(size=size),
        arrival_s=np.round(arrival, 3),
        deadline_s=np.round(deadline, 3),
    )


def generate_instance(cfg: SyntheticInstance, seeds: SeedManager, name: str = "synthetic") -> Instance:
    """Instance drawn from the streams ``targets``, ``priorities``, ``arrivals`` and ``instance``.

    In every round each satellite flies over ``cells_per_pass`` distinct classes, one after the
    other, during an illuminated interval; an open target of the class is visible with
    probability ``p_visible``. "Open" means arrived and not expired: whether it has been served
    depends on the learner and is handled during the episode.
    """
    targets, rng, sat = _requests(cfg, seeds), seeds.fresh_generator("instance"), cfg.satellite
    names = [f"sat{j}" for j in range(cfg.n_satellites)]
    half_swath = cfg.altitude_km * np.tan(np.radians(sat.max_off_nadir_deg))
    part, rounds = cfg.lit_s / cfg.cells_per_pass, []
    for t in range(1, cfg.n_rounds + 1):
        t0 = (t - 1) * cfg.period_s
        is_open = (targets.arrival_s <= t0) & (targets.deadline_s > t0)
        cols: list[list[np.ndarray]] = [[], [], [], []]  # satellite, target, t_p, line of sight
        for j in range(cfg.n_satellites):
            lit0 = t0 + rng.uniform(0.0, cfg.period_s - cfg.lit_s)
            for k, c in enumerate(rng.permutation(cfg.n_classes)[: cfg.cells_per_pass]):
                candidates = np.flatnonzero(is_open & (targets.cell == c))
                visible = candidates[rng.uniform(size=len(candidates)) < cfg.p_visible]
                tau = lit0 + part * (k + rng.uniform(size=len(visible)))
                y = rng.uniform(-half_swath, half_swath, len(visible))
                half = np.sqrt(half_swath**2 - y**2) / cfg.ground_speed_km_s
                for i, tau_i, y_i, h_i in zip(visible.tolist(), tau, y, half):
                    s = start_times(tau_i - h_i, tau_i + h_i, sat.observation_s, cfg.delta_s)
                    s = s[(s >= lit0) & (s < min(lit0 + cfg.lit_s, t * cfg.period_s)) & (s + sat.observation_s <= targets.deadline_s[i])]
                    los = np.column_stack([cfg.ground_speed_km_s * (tau_i - s), np.full(len(s), y_i), np.full(len(s), cfg.altitude_km)])
                    for col, x in zip(cols, (np.full(len(s), j), np.full(len(s), i), s, los)):
                        col.append(x)
        j, i, s = (np.concatenate(x) if x else np.empty(0, dtype=int) for x in cols[:3])
        los = np.concatenate(cols[3]) if cols[3] else np.empty((0, 3))
        dist = np.linalg.norm(los, axis=1)
        phi = np.degrees(np.arccos(np.clip(cfg.altitude_km / dist, -1.0, 1.0)))
        order = np.lexsort((i, s, j))  # by satellite, start time, target: as in the simulator catalogue
        rounds.append(make_round_tasks(
            names, targets.target_id, j[order], i[order], s[order], np.full(len(s), sat.observation_s),
            phi[order], (los / dist[:, None])[order],
        ))
    shape = (cfg.n_satellites, cfg.n_rounds)
    return Instance(
        meta=InstanceMeta(name, "synthetic", seeds.master_seed, cfg.n_rounds, cfg.period_s, cfg.n_classes, cfg.delta_s, "local_flat"),
        satellites=tuple(SatelliteParams.from_config(n, sat) for n in names),
        memory_budget=np.full(shape, sat.memory_budget),
        energy_budget=np.full(shape, sat.energy_budget),
        targets=targets,
        rounds=tuple(rounds),
    ).validate()
