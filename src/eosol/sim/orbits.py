"""Orbital elements of the constellation, computed deterministically from the config.

BSK-RL's ``walker_delta`` uses the mean Earth radius, a non-standard phasing and random
offsets drawn from global state (see implementazione/00_note_bsk_rl.md); we compute the
elements ourselves. No randomness here: offsets come from the config.
"""

from __future__ import annotations

from dataclasses import dataclass

from eosol.config.models import ExplicitConstellation, ScenarioConfig, WalkerDelta
from eosol.geometry import R_EQ_M, keplerian_period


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
            raan_deg=o.raan_deg,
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
