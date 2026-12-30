"""Quick test of the physics against the abstract model.

Three measurements on a BSK-RL scenario:

1. transition times between random targets, to fit ω, α and ΔS of (A2);
2. difference between the requested and the real acquisition time;
3. whether the stored bits identify the images.

The satellites are commanded directly through their flight software, without the action
builder of BSK-RL, and the simulator is advanced one second at a time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from Basilisk.utilities import RigidBodyKinematics, macros
from scipy.optimize import least_squares

from eosol.config.models import Arrivals, ScenarioConfig, Slew
from eosol.core.transitions import pointing_angle_deg, slew_time_s, transition_time_s
from eosol.seeding import SeedManager
from eosol.sim.builder import build_env
from eosol.sim.tasks import TaskCatalog

#: [MRP norm] pointing error below which BSK-RL takes the image (its default).
ATTITUDE_TOLERANCE = 0.01

#: Minimum density of the targets during the measurements.
TARGETS_PER_CELL = 60

#: [s] a transition that needs longer than this is discarded: the target went out of sight.
MAX_TRANSITION_S = 240


@dataclass(frozen=True)
class SlewFit:
    """Parameters of (A2) fitted on measured transitions, with the residuals of the fit."""

    omega_max_deg_s: float
    alpha_max_deg_s2: float
    settle_s: float
    residuals_s: np.ndarray  # measured minus predicted ΔT, without margin

    def slew(self, margin_s: float = 0.0) -> Slew:
        return Slew(
            omega_max_deg_s=self.omega_max_deg_s, alpha_max_deg_s2=self.alpha_max_deg_s2,
            settle_s=self.settle_s, margin_s=margin_s,
        )

    def margin_s(self, quantile: float = 0.95) -> float:
        """Margin that covers the given share of the measured transitions."""
        return float(max(0.0, np.quantile(self.residuals_s, quantile)))


def fit_slew(angle_deg: np.ndarray, time_s: np.ndarray) -> SlewFit:
    """Least-squares fit of ΔT = ΔV(θ; ω, α) + ΔS. Several starting points: the two branches of
    (A2) make the problem non-convex."""
    angle, time = np.asarray(angle_deg, dtype=float), np.asarray(time_s, dtype=float)

    def residuals(x: np.ndarray) -> np.ndarray:
        slew = Slew(omega_max_deg_s=x[0], alpha_max_deg_s2=x[1], settle_s=0.0)
        return time - slew_time_s(angle, slew) - x[2]

    fits = [
        least_squares(residuals, (w, a, 20.0), bounds=([0.05, 0.005, 0.0], [20.0, 20.0, 300.0]))
        for w in (1.0, 3.0) for a in (0.05, 0.5, 3.0)
    ]
    best = min(fits, key=lambda f: f.cost)
    return SlewFit(*(float(x) for x in best.x), residuals_s=best.fun)


class _Bench:
    """A scenario advanced second by second, with direct access to the satellites."""

    def __init__(self, cfg: ScenarioConfig, seed: int) -> None:
        # more pairs to measure: denser targets, all available from the start (same physics)
        cells = cfg.cells.model_copy(update={"targets_per_cell": max(cfg.cells.targets_per_cell, TARGETS_PER_CELL)})
        cfg = cfg.model_copy(update={"cells": cells, "arrivals": Arrivals()})
        self.cfg, self.built = cfg, build_env(cfg, SeedManager(seed))
        self.built.env.reset(seed=0)
        self.sats = list(self.built.env.satellites)
        self.catalog = TaskCatalog(cfg, self.built)
        self.targets = {t.name: t for t in self.built.env.scenario.targets}
        self.end_s = int(cfg.horizon.n_rounds * self.built.round_period_s)

    @property
    def time(self) -> int:
        return round(self.built.env.simulator.sim_time)

    def tick(self) -> None:
        sim = self.built.env.simulator
        sim.ConfigureStopTime(macros.sec2nano(self.time + 1))
        sim.ExecuteSimulation()

    def candidates(self) -> dict[str, dict[int, list]]:
        """Tasks of the whole episode by satellite and start time."""
        out: dict[str, dict[int, list]] = {s.name: {} for s in self.sats}
        for t in range(1, self.cfg.horizon.n_rounds + 1):
            for p in self.catalog.tasks_of_round(t):
                out[p.sat].setdefault(p.start_s, []).append(p)
        return out

    @staticmethod
    def boresight(sat) -> np.ndarray:
        """Instrument direction in the inertial frame."""
        sigma = sat.dynamics.simpleNavObject.attOutMsg.read().sigma_BN
        return RigidBodyKinematics.MRP2C(np.asarray(sigma)).T @ np.array([0.0, 0.0, 1.0])

    @staticmethod
    def pointing_error(sat) -> float:
        return float(np.linalg.norm(sat.fsw.attGuidMsg.read().sigma_BR))

    @staticmethod
    def stored_bits(sat) -> float:
        return float(sat.dynamics.storageUnit.storageUnitDataOutMsg.read().storageLevel)


def measure_transitions(cfg: ScenarioConfig, seed: int = 0) -> np.ndarray:
    """Fly random sequences of targets and time every transition.

    The angle is the one of (A3): between the pointing at the start of the previous
    observation (d_p before the command) and the pointing on arrival.

    Returns:
        Array (n, 2) of angle [deg] and time [s] from the command to a settled pointing.
    """
    bench, rng = _Bench(cfg, seed), np.random.default_rng([seed, 1])
    hold, starts = int(np.ceil(cfg.satellite.observation_s)), bench.candidates()
    state = {s.name: dict(target=None, command=0, settled=None, start=None) for s in bench.sats}
    out = []
    while bench.time < bench.end_s:
        bench.tick()
        now = bench.time
        for sat in bench.sats:
            st = state[sat.name]
            if st["target"] is not None and st["settled"] is None:
                if now > st["command"] and bench.pointing_error(sat) < ATTITUDE_TOLERANCE:
                    here = bench.boresight(sat)
                    if st["start"] is not None:
                        out.append((float(pointing_angle_deg(st["start"], here)), now - st["command"]))
                    st.update(settled=now, start=here)
                elif now - st["command"] > MAX_TRANSITION_S:
                    st.update(target=None, start=None)
            if st["target"] is None or (st["settled"] is not None and now >= st["settled"] + hold):
                near = [p for dt in range(20, 50) for p in starts[sat.name].get(now + dt, []) if p.target_id != st["target"]]
                if near:
                    p = near[rng.integers(len(near))]
                    sat.fsw.action_image(bench.targets[p.target_id].r_LP_P, sat.buffer_name)
                    st.update(target=p.target_id, command=now, settled=None)
                elif st["target"] is not None:
                    st.update(target=None, start=None)  # nothing in sight: the next one has no known origin
    return np.array(out).reshape(-1, 2)


def measure_acquisitions(cfg: ScenarioConfig, slew: Slew, seed: int = 0, tolerance_s: tuple[float, float] = (0.5, 5.0)) -> list[dict]:
    """Command timed images with a random slack over ΔT and record what happens.

    Args:
        cfg: Scenario.
        slew: Parameters of (A2) used to choose the next task.
        seed: Seed of targets and choices.
        tolerance_s: Time accepted by the instrument before and after t_p.

    Returns:
        One row per attempt: ``slack_s`` over ΔT, ``gap_s`` = real minus requested time
        (``None`` if no image was taken), ``bits`` stored by the image.
    """
    # nothing is downlinked here: a full storage would look like a failed pointing
    args = {
        **cfg.satellite.bsk_sat_args, "dataStorageCapacity": 1e13,
        "timeToleranceLower": tolerance_s[0], "timeToleranceUpper": tolerance_s[1],
    }
    cfg = cfg.model_copy(update={"satellite": cfg.satellite.model_copy(update={"bsk_sat_args": args})})
    bench, rng = _Bench(cfg, seed), np.random.default_rng([seed, 2])
    hold, starts = int(np.ceil(cfg.satellite.observation_s)), bench.candidates()
    current: dict[str, dict | None] = {s.name: None for s in bench.sats}
    level = {s.name: bench.stored_bits(s) for s in bench.sats}
    out = []
    while bench.time < bench.end_s:
        bench.tick()
        now = bench.time
        for sat in bench.sats:
            cur, bits = current[sat.name], bench.stored_bits(sat)
            if cur is not None and bits > level[sat.name] and cur["gap_s"] is None:
                cur.update(gap_s=now - cur["task"].start_s, bits=bits - level[sat.name])
            level[sat.name] = bits
            if cur is not None and now < cur["task"].start_s + hold:
                continue
            origin = bench.boresight(sat) if cur is None else np.asarray(cur["task"].pointing)
            if cur is not None and cur["slack_s"] is not None:
                out.append({k: cur[k] for k in ("slack_s", "gap_s", "bits")})
            choices = []
            for dt in range(10, 150):
                for p in starts[sat.name].get(now + dt, []):
                    slack = dt - float(transition_time_s(slew_time_s(pointing_angle_deg(origin, p.pointing), slew), slew))
                    if -10 <= slack <= 30 and (cur is None or p.target_id != cur["task"].target_id):
                        choices.append((p, slack))
            current[sat.name] = None
            if choices:
                p, slack = choices[rng.integers(len(choices))]
                sat.fsw.action_image(bench.targets[p.target_id].r_LP_P, sat.buffer_name, imaging_time=p.start_s - now)
                # the first task after a pause starts from an attitude the model does not know
                current[sat.name] = dict(task=p, slack_s=None if cur is None else slack, gap_s=None, bits=None)
    return out
