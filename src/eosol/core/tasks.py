"""Task p: an observation of target i(p) by satellite j starting at t_p (A1).

Shared by the simulator catalogue and by the abstract instances. The id string is the key of
the random outcomes (A17): both levels must build it with :func:`task_id`, so that the same
seed gives the same Z and ξ. This module does not import BSK-RL.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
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


def start_times(t0: float, t1: float, duration_s: float, delta_s: float) -> np.ndarray:
    """Start times (A1) of the tasks in the window [t0, t1], in whole seconds.

    The bounds are taken to the millisecond, as in the ``windows`` table of the log.
    """
    s, last = int(np.ceil(round(t0, 3))), round(t1, 3) - duration_s
    if last < s:
        return np.empty(0, dtype=int)
    return s + int(delta_s) * np.arange(int((last - s + 1e-9) // delta_s) + 1)
