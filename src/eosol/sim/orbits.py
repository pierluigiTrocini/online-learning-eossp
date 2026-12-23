"""Orbital elements of the constellation, computed deterministically from the config.

BSK-RL's ``walker_delta`` uses the mean Earth radius, a non-standard phasing and random
offsets drawn from global state (see implementazione/00_note_bsk_rl.md); we compute the
elements ourselves. No randomness here: offsets come from the config.
"""

from __future__ import annotations

from dataclasses import dataclass

from eosol.config.models import ExplicitConstellation, ScenarioConfig, WalkerDelta
from eosol.geometry import R_EQ_M, keplerian_period
from eosol.sim.sun import days_since_j2000, mean_sun_right_ascension_deg


@dataclass(frozen=True)
class OrbitElements:
    """Classical elements; angles in degrees, semi-major axis in metres."""

    name: str
    a_m: float
    e: float
    i_deg: float
    raan_deg: float
    argp_deg: float
    f_deg: float

    @property
    def period_s(self) -> float:
        return keplerian_period(self.a_m)

    @property
    def altitude_m(self) -> float:
        return self.a_m - R_EQ_M


def raan_from_ltdn(ltdn_h: float, epoch_utc: str) -> float:
    """RAAN [deg] of an orbit whose descending node has local mean time ``ltdn_h`` at the epoch.

    RAAN = α_sun + 15°·(LTDN − 12) + 180° (mod 360), with α_sun the right ascension of the
    mean Sun. Precession of the equinox since J2000 (~0.3° in 2021) is neglected.
    """
    alpha = mean_sun_right_ascension_deg(days_since_j2000(epoch_utc))
    return (alpha + 15.0 * (ltdn_h - 12.0) + 180.0) % 360.0


def walker_delta(c: WalkerDelta) -> list[OrbitElements]:
    """Walker-delta i:T/P/F.

    Plane j has RAAN j·360/P; satellite k in plane j has argument of latitude
    k·360/S + j·F·360/T (S satellites per plane, T = P·S).
    """
    P, S = c.n_planes, c.sats_per_plane
    T = P * S
    out = []
    for j in range(P):
        for k in range(S):
            u = (k * 360.0 / S + j * c.phasing * 360.0 / T + c.anomaly_offset_deg) % 360.0
            out.append(
                OrbitElements(
                    name=f"sat{j * S + k}",
                    a_m=R_EQ_M + c.altitude_km * 1e3,
                    e=0.0,
                    i_deg=c.inclination_deg,
                    raan_deg=(j * 360.0 / P + c.raan_offset_deg) % 360.0,
                    argp_deg=0.0,
                    f_deg=u,
                )
            )
    return out


def constellation_orbits(cfg: ScenarioConfig) -> list[OrbitElements]:
    c = cfg.constellation
    if isinstance(c, WalkerDelta):
        return walker_delta(c)
    assert isinstance(c, ExplicitConstellation)
    return [
        OrbitElements(
            name=o.name or f"sat{n}",
            a_m=R_EQ_M + o.altitude_km * 1e3,
            e=o.eccentricity,
            i_deg=o.inclination_deg,
            raan_deg=raan_from_ltdn(o.ltdn_h, cfg.simulation.epoch_utc) if o.ltdn_h is not None else o.raan_deg or 0.0,
            argp_deg=o.arg_periapsis_deg,
            f_deg=o.true_anomaly_deg,
        )
        for n, o in enumerate(c.orbits)
    ]


def round_period_s(cfg: ScenarioConfig) -> float:
    """Π: from the config, or the Keplerian period of the first (reference) orbit."""
    if cfg.horizon.round_period_s is not None:
        return cfg.horizon.round_period_s
    return constellation_orbits(cfg)[0].period_s
