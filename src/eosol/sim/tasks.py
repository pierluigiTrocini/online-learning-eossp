"""R2: catalogue of the executable tasks of each round (stable arms).

A task p is an observation of target i by satellite j starting at t_p. The access windows
come from BSK-RL; here they are discretized with step δ (A1):

    t_p ∈ {s + mδ : m ∈ N, t_p + d_p ≤ e},   s = window opening rounded up to a second.

The grid starts at the window, not at the round, so a window across two rounds yields each
task exactly once. Start times are whole seconds, hence task ids do not depend on
floating-point noise. The id (satellite, target, t_p) is the key of the outcomes (A17).
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from eosol.config.models import ScenarioConfig
from eosol.sim.builder import BuiltScenario
from eosol.sim.sun import days_since_j2000, sun_direction_ecef

#: Earth rotation rate [rad/s] (sidereal), used only between two trajectory samples (30 s).
_EARTH_RATE = np.radians(360.98564736629) / 86400.0


@dataclass(frozen=True)
class Task:
    """Task p: satellite, target i(p), class c(p) and geometry at the start time t_p."""

    task_id: str
    t: int  # round (1-based): t_p in [(t-1)Π, tΠ)
    sat: str
    target_id: str
    cell_id: int  # c(p) (A6)
    start_s: int  # t_p
    duration_s: float  # d_p
    off_nadir_deg: float  # φ_p
    pointing: tuple[float, float, float]  # unit vector satellite → target, inertial (J2000) frame

    def row(self) -> dict[str, Any]:
        """Row of the ``tasks`` table."""
        return {**asdict(self), "pointing": list(self.pointing)}


def task_id(sat: str, target_id: str, start_s: int) -> str:
    return f"{sat}|{target_id}|{start_s}"


def start_times(t0: float, t1: float, duration_s: float, delta_s: float) -> np.ndarray:
    """Start times (A1) of the tasks in the window [t0, t1], in whole seconds.

    The bounds are taken to the millisecond, as in the ``windows`` table of the log.
    """
    s, last = int(np.ceil(round(t0, 3))), round(t1, 3) - duration_s
    if last < s:
        return np.empty(0, dtype=int)
    return s + int(delta_s) * np.arange(int((last - s + 1e-9) // delta_s) + 1)


def _inertial_to_fixed(trajectory, times: np.ndarray) -> np.ndarray:
    """Rotation matrices inertial → Earth-fixed at ``times``: the last sample of the BSK-RL
    trajectory, then the Earth's spin up to the requested time."""
    k = np.searchsorted(trajectory.times, times + 1e-6, side="right") - 1
    a = _EARTH_RATE * (times - trajectory.times[k])
    spin = np.zeros((len(times), 3, 3))
    spin[:, 0, 0] = spin[:, 1, 1] = np.cos(a)
    spin[:, 0, 1], spin[:, 1, 0], spin[:, 2, 2] = np.sin(a), -np.sin(a), 1.0
    return spin @ np.asarray(trajectory._J20002Pfix_log)[k]  # no public accessor in BSK-RL 1.3.12


class TaskCatalog:
    """Tasks of every round of the episode.

    Geometry, illumination and deadlines do not depend on the actions: they are computed once.
    Which targets are available (A4) is decided round by round in :meth:`tasks_of_round`.

    Args:
        cfg: Validated scenario.
        built: Built scenario whose environment has already been reset.
    """

    def __init__(self, cfg: ScenarioConfig, built: BuiltScenario) -> None:
        self.built, self.n_rounds, self.period_s = built, cfg.horizon.n_rounds, built.round_period_s
        self.duration_s, self.delta_s = cfg.satellite.observation_s, cfg.discretization.delta_s
        self._d0 = days_since_j2000(cfg.simulation.epoch_utc)
        self._sin_min_sun = np.sin(np.radians(cfg.illumination.min_sun_elev_deg))
        self._rounds: dict[int, list[Task]] = {t: [] for t in range(1, self.n_rounds + 1)}
        for sat in sorted(built.env.satellites, key=lambda s: s.name):
            self._add_satellite(sat)
        for tasks in self._rounds.values():
            tasks.sort(key=lambda p: (p.sat, p.start_s, p.target_id))

    def _add_satellite(self, sat) -> None:
        # BSK-RL stops at a multiple of 600 s, which may cut the observations across TΠ
        missing = self.n_rounds * self.period_s + self.duration_s - sat.window_calculation_time
        if missing > 0:
            sat.calculate_additional_windows(missing)

        ids, starts, r_tgt = [], [], []
        for opp in sat.opportunities:
            if opp["type"] != "target":
                continue
            tgt = self.built.target_by_id[opp["object"].name]
            s = start_times(*opp["window"], self.duration_s, self.delta_s)
            s = s[s < self.n_rounds * self.period_s]
            if tgt.deadline_s is not None:
                s = s[s + self.duration_s <= tgt.deadline_s]
            ids += [tgt] * len(s)
            starts.append(s)
            r_tgt.append(np.tile(opp["r_LP_P"], (len(s), 1)))
        if not ids:
            return
        tp, r_t = np.concatenate(starts), np.concatenate(r_tgt)

        up = r_t / np.linalg.norm(r_t, axis=1, keepdims=True)
        lit = np.sum(up * sun_direction_ecef(self._d0 + tp / 86400.0).T, axis=1) >= self._sin_min_sun
        ids, tp, r_t = [i for i, ok in zip(ids, lit) if ok], tp[lit], r_t[lit]
        if not ids:
            return

        r_s = sat.trajectory.r_BP_P(tp)
        los = r_t - r_s
        los /= np.linalg.norm(los, axis=1, keepdims=True)
        cos_phi = -np.sum(los * r_s, axis=1) / np.linalg.norm(r_s, axis=1)
        phi = np.degrees(np.arccos(np.clip(cos_phi, -1.0, 1.0)))
        pointing = np.einsum("nji,nj->ni", _inertial_to_fixed(sat.trajectory, tp), los)  # C^T · los

        rounds = (tp // self.period_s).astype(int) + 1
        for tgt, s, t, f, u in zip(ids, tp.tolist(), rounds.tolist(), phi.tolist(), pointing.tolist()):
            self._rounds[t].append(
                Task(
                    task_id=task_id(sat.name, tgt.target_id, s), t=t, sat=sat.name, target_id=tgt.target_id,
                    cell_id=tgt.cell_id, start_s=s, duration_s=self.duration_s, off_nadir_deg=round(f, 4),
                    pointing=tuple(round(x, 9) for x in u),
                )
            )

    def tasks_of_round(self, t: int, served: Collection[str] = frozenset()) -> list[Task]:
        """Tasks of round ``t`` whose target is in U_t (A4), sorted by satellite, start and target.

        A target is in U_t if it arrived by the start of the round, a_i ≤ (t−1)Π, and is not
        in D_t. Empty for t outside 1..T.

        Args:
            t: Round index, 1-based.
            served: D_t, targets with a success already delivered to the ground.
        """
        t0, arrival = (t - 1) * self.period_s, self.built.target_by_id
        return [p for p in self._rounds.get(t, []) if p.target_id not in served and arrival[p.target_id].arrival_s <= t0]
