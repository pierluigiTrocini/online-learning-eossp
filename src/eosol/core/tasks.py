"""Task p: an observation of target i(p) by satellite j starting at t_p (A1).

Shared by the simulator catalogue and by the abstract instances. The id string is the key of
the random outcomes (A17): both levels must build it with :func:`task_id`, so that the same
seed gives the same Z and ξ. This module does not import BSK-RL.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any

import numpy as np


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
    """Stable id of a task. ``start_s`` is a whole number of seconds."""
    return f"{sat}|{target_id}|{start_s}"


def target_of(task_id: str) -> str:
    """Target id inside a task id."""
    return task_id.split("|", 1)[1].rsplit("|", 1)[0]


def start_times(t0: float, t1: float, duration_s: float, delta_s: float) -> np.ndarray:
    """Start times (A1) of the tasks in the window [t0, t1], in whole seconds.

    The bounds are taken to the millisecond, as in the ``windows`` table of the log.
    """
    s, last = int(np.ceil(round(t0, 3))), round(t1, 3) - duration_s
    if last < s:
        return np.empty(0, dtype=int)
    return s + int(delta_s) * np.arange(int((last - s + 1e-9) // delta_s) + 1)


@dataclass(frozen=True)
class RoundTasks:
    """Θ of one round before the availability filter (A4), one entry per task p."""

    task_id: np.ndarray  # built-in ``str`` objects: they are the keys of (A17)
    sat: np.ndarray  # index j
    target: np.ndarray  # index of i(p)
    start_s: np.ndarray  # t_p, whole seconds from the start of the episode
    duration_s: np.ndarray  # d_p
    off_nadir_deg: np.ndarray  # φ_p
    pointing: np.ndarray  # (n, 3) unit vectors

    def __len__(self) -> int:
        return len(self.sat)

    def take(self, index: np.ndarray) -> RoundTasks:
        """Subset of the tasks (boolean mask or integer indices)."""
        return RoundTasks(*(getattr(self, f.name)[index] for f in fields(self)))


def make_round_tasks(sat_names, target_ids, sat, target, start_s, duration_s, off_nadir_deg, pointing) -> RoundTasks:
    """Build the tasks of a round from indices and geometry; the ids are derived."""
    sat, target, start_s = (np.asarray(x, dtype=np.int64).reshape(-1) for x in (sat, target, start_s))
    ids = np.empty(len(sat), dtype=object)
    ids[:] = [task_id(sat_names[j], target_ids[i], s) for j, i, s in zip(sat.tolist(), target.tolist(), start_s.tolist())]
    return RoundTasks(
        ids, sat, target, start_s, np.asarray(duration_s, dtype=float).reshape(-1),
        np.asarray(off_nadir_deg, dtype=float).reshape(-1), np.asarray(pointing, dtype=float).reshape(-1, 3),
    )
