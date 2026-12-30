"""Transition time between two tasks (A2): bang-bang slew plus stabilization.

    ΔV = 2·√(θ/α)       if θ ≤ ω²/α
    ΔV = θ/ω + ω/α      otherwise
    ΔT = ΔV + ΔS + margin

The margin makes ΔT longer but consumes no energy: (13) uses ΔV alone.
"""

from __future__ import annotations

import numpy as np

from eosol.config.models import Slew


def pointing_angle_deg(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Angle θ_pq [deg] between unit vectors, over the last axis (broadcasting)."""
    return np.degrees(np.arccos(np.clip(np.sum(np.asarray(u) * np.asarray(v), axis=-1), -1.0, 1.0)))


def slew_time_s(angle_deg: np.ndarray, slew: Slew) -> np.ndarray:
    """ΔV [s] of a slew of ``angle_deg`` (A2)."""
    w, a, angle = slew.omega_max_deg_s, slew.alpha_max_deg_s2, np.asarray(angle_deg, dtype=float)
    return np.where(angle <= w * w / a, 2.0 * np.sqrt(angle / a), angle / w + w / a)


def transition_time_s(slew_s: np.ndarray, slew: Slew) -> np.ndarray:
    """ΔT [s] of a transition whose slew lasts ``slew_s`` = ΔV."""
    return slew_s + slew.settle_s + slew.margin_s
