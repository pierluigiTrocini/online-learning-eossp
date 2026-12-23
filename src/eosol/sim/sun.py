"""Position of the Sun and its elevation at a ground target.

BSK-RL does not check whether a ground target is in daylight. Low-precision solar formulas
(Astronomical Almanac, ~0.01° between 1950 and 2050) are enough for the illumination
threshold. This module does not import BSK-RL.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np

from eosol.geometry import latlon_to_ecef

_J2000 = datetime(2000, 1, 1, 12)


def parse_epoch(epoch_utc: str) -> datetime:
    """Parse the Basilisk epoch format, e.g. ``"2021 JUN 21 00:00:00.000 (UTC)"``."""
    return datetime.strptime(epoch_utc.replace("(UTC)", "").strip(), "%Y %b %d %H:%M:%S.%f")


def days_since_j2000(epoch_utc: str, t_s: float = 0.0) -> float:
    """Days from J2000 to ``t_s`` seconds after the epoch (UTC, UT1 and TT not distinguished)."""
    return ((parse_epoch(epoch_utc) - _J2000).total_seconds() + t_s) / 86400.0


def mean_sun_right_ascension_deg(d: float) -> float:
    """Right ascension of the mean Sun [deg], equal to its mean longitude."""
    return (280.460 + 0.9856474 * d) % 360.0


def sun_direction_ecef(d: float) -> np.ndarray:
    """Unit vector Earth → Sun in the Earth-fixed frame, ``d`` days after J2000."""
    g = np.radians(357.528 + 0.9856003 * d)  # mean anomaly
    lam = np.radians(280.460 + 0.9856474 * d + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g))  # ecliptic longitude
    eps = np.radians(23.439 - 4e-7 * d)  # obliquity
    alpha = np.arctan2(np.cos(eps) * np.sin(lam), np.cos(lam))
    delta = np.arcsin(np.sin(eps) * np.sin(lam))
    lon = alpha - np.radians(280.46061837 + 360.98564736629 * d)  # minus Greenwich sidereal angle
    return np.array([np.cos(delta) * np.cos(lon), np.cos(delta) * np.sin(lon), np.sin(delta)])


def sun_elevation_deg(lat_deg: float, lon_deg: float, d: float) -> float:
    """Elevation of the Sun above the horizon of a target (spherical Earth, no refraction)."""
    up = latlon_to_ecef(lat_deg, lon_deg, 1.0)
    return float(np.degrees(np.arcsin(np.clip(up @ sun_direction_ecef(d), -1.0, 1.0))))
