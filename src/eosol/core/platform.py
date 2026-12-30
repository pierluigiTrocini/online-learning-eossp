"""Known platform parameters of a satellite in the abstract model: (A2), (12), (13)."""

from __future__ import annotations

from dataclasses import dataclass

from eosol.config.models import Satellite, Slew


@dataclass(frozen=True)
class SatelliteParams:
    """Parameters of satellite j. Budgets are not here: they may change with the round."""

    name: str
    slew: Slew  # ω, α, ΔS and margin (A2)
    memory_rate: float  # M^I [images/s]
    imaging_power_w: float  # E^I
    slew_power_w: float  # E^M

    @classmethod
    def from_config(cls, name: str, cfg: Satellite) -> SatelliteParams:
        return cls(name, cfg.slew, cfg.memory_rate, cfg.imaging_power_w, cfg.slew_power_w)
