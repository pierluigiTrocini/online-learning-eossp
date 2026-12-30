"""Exogenous changes known to the learner: priority events and loss of the energy budget."""

from __future__ import annotations

import numpy as np

from eosol.config.models import NonStationarity


def priority_at(priority: np.ndarray, cell: np.ndarray, change: NonStationarity | None, t: int) -> np.ndarray:
    """ρ of every target in round ``t``: factors of the active events, at most 1.

    Args:
        priority: Base ρ of the targets.
        cell: c of the targets.
        change: Changes of the episode, or ``None``.
        t: Round, 1-based.
    """
    out = np.asarray(priority, dtype=float)
    for e in change.priority_events if change is not None else ():
        if e.t <= t and (e.n_rounds is None or t < e.t + e.n_rounds):
            hit = np.ones(len(out), dtype=bool) if e.cells is None else np.isin(cell, e.cells)
            out = np.where(hit, out * e.factor, out)
    return np.minimum(out, np.maximum(priority, 1.0))


def energy_fraction(change: NonStationarity | None, t: int, n_rounds: int) -> float:
    """Share of the initial E^C available in round ``t`` (decision 13: exogenous)."""
    if change is None:
        return 1.0
    if change.energy_shape == "step":
        return change.energy_final_fraction if t >= change.energy_step_round else 1.0
    return 1.0 - (1.0 - change.energy_final_fraction) * (t - 1) / max(n_rounds - 1, 1)
