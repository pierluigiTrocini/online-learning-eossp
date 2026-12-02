"""Small geometry helpers (Earth-fixed frame, spherical Earth of radius R_eq)."""

from __future__ import annotations

import numpy as np

#: Equatorial Earth radius [m], same value as Basilisk ``orbitalMotion.REQ_EARTH``.
R_EQ_M = 6378136.6
#: Earth gravitational parameter [m^3/s^2], same value as Basilisk.
MU_EARTH = 3.986004418e14


def latlon_to_ecef(lat_deg: float, lon_deg: float, radius_m: float = R_EQ_M) -> np.ndarray:
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    return radius_m * np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def ecef_to_latlon(r: np.ndarray) -> tuple[float, float]:
    """Geocentric latitude and longitude [deg] of an Earth-fixed position."""
    r = np.asarray(r, dtype=float)
    lat = np.degrees(np.arcsin(r[2] / np.linalg.norm(r)))
    lon = np.degrees(np.arctan2(r[1], r[0]))
    return float(lat), float(lon)


def off_nadir_deg(r_sat: np.ndarray, r_target: np.ndarray) -> float:
    """Off-nadir angle φ [deg] of the line of sight from the satellite to the target."""
    nadir = -np.asarray(r_sat, dtype=float)
    los = np.asarray(r_target, dtype=float) - np.asarray(r_sat, dtype=float)
    c = nadir @ los / (np.linalg.norm(nadir) * np.linalg.norm(los))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def min_elevation_for_off_nadir(off_nadir_deg_max: float, altitude_m: float, radius_m: float = R_EQ_M) -> float:
    """Elevation [rad] seen from the ground that corresponds to a maximum off-nadir angle.

    Spherical geometry: cos(e) = (R + h) / R * sin(η).
    """
    ratio = (radius_m + altitude_m) / radius_m * np.sin(np.radians(off_nadir_deg_max))
    if ratio >= 1.0:
        return 0.0
    return float(np.arccos(ratio))


def keplerian_period(semi_major_axis_m: float) -> float:
    """Keplerian period Π [s]."""
    return float(2 * np.pi * np.sqrt(semi_major_axis_m**3 / MU_EARTH))
