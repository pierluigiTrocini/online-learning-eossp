"""Pydantic models of the scenario YAML (implementation plan 01, §3.2).

Every scenario parameter lives in the YAML file; nothing scenario-specific is hard-coded.
Unknown keys are rejected (``extra="forbid"``) so that typos fail loudly.
All values are neutral and illustrative: no real mission is modelled.
"""

from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = 1


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Horizon(_Strict):
    """Episode length in rounds (orbits)."""

    n_rounds: int = Field(gt=0, description="T: number of rounds (orbits) per episode.")
    round_period_s: float | None = Field(
        default=None,
        gt=0,
        description="Π [s]. If omitted, the Keplerian period of the reference orbit "
        "(first satellite) is used.",
    )


class WalkerDelta(_Strict):
    """Walker-delta constellation i:T/P/F (T = n_planes * sats_per_plane)."""

    type: Literal["walker_delta"]
    n_planes: int = Field(gt=0)
    sats_per_plane: int = Field(gt=0)
    altitude_km: float = Field(gt=100)
    inclination_deg: float = Field(ge=0, le=180)
    phasing: int = Field(ge=0, description="Walker phasing factor F, integer in [0, P-1].")
    raan_offset_deg: float = 0.0
    anomaly_offset_deg: float = 0.0

    @model_validator(mode="after")
    def _phasing_range(self) -> "WalkerDelta":
        if self.phasing >= self.n_planes:
            raise ValueError("phasing F must be in [0, n_planes - 1]")
        return self


class KeplerianElements(_Strict):
    """Circular or elliptical orbit given explicitly."""

    name: str | None = None
    altitude_km: float = Field(gt=100, description="Altitude of the semi-major axis above R_eq.")
    eccentricity: float = Field(default=0.0, ge=0, lt=1)
    inclination_deg: float = Field(ge=0, le=180)
    raan_deg: float = 0.0
    arg_periapsis_deg: float = 0.0
    true_anomaly_deg: float = 0.0


class ExplicitConstellation(_Strict):
    type: Literal["explicit"]
    orbits: list[KeplerianElements] = Field(min_length=1)


Constellation = Annotated[Union[WalkerDelta, ExplicitConstellation], Field(discriminator="type")]


class Slew(_Strict):
    """Bang-bang slew parameters of the abstract model (A2). Not used by BSK-RL physics."""

    omega_max_deg_s: float = Field(gt=0)
    alpha_max_deg_s2: float = Field(gt=0)


class Satellite(_Strict):
    """Defaults shared by all satellites."""

    memory_budget: float = Field(default=1.0, gt=0, description="Per-orbit memory budget, normalized (12).")
    energy_budget: float = Field(default=1.0, gt=0, description="Per-orbit energy budget, normalized (13).")
    max_off_nadir_deg: float = Field(gt=0, lt=90)
    slew: Slew
    initial_battery_fraction: float = Field(default=0.8, gt=0, le=1)
    n_ahead_image: int = Field(default=8, gt=0, description="Image action: number of upcoming targets.")
    bsk_sat_args: dict[str, float | int | list[float]] = Field(
        default_factory=dict,
        description="Constant overrides of BSK-RL sat_args (e.g. batteryStorageCapacity). "
        "Constants only: random draws are never delegated to BSK-RL.",
    )


class GroundStation(_Strict):
    name: str
    lat_deg: float = Field(ge=-90, le=90)
    lon_deg: float = Field(ge=-180, le=180)
    altitude_m: float = 0.0


class Ground(_Strict):
    min_elev_deg: float = Field(default=10.0, ge=0, lt=90, description="Same for all stations (BSK-RL).")
    stations: list[GroundStation] = Field(min_length=1)


class Cells(_Strict):
    """Lat/lon grid of side γ (A6); in point 1 the cells only place the targets."""

    gamma_deg: float = Field(gt=0, le=90)
    targets_per_cell: int = Field(gt=0)

    @model_validator(mode="after")
    def _divides(self) -> "Cells":
        for span in (180.0, 360.0):
            if abs(span / self.gamma_deg - round(span / self.gamma_deg)) > 1e-9:
                raise ValueError("gamma_deg must divide both 180 and 360")
        return self


class Discretization(_Strict):
    delta_s: float = Field(gt=0, description="δ [s]: step of the discretized windows (A1).")


class Simulation(_Strict):
    epoch_utc: str = Field(
        default="2026 JAN 01 00:00:00.000 (UTC)",
        description="Fixed epoch (BSK-RL would otherwise draw a random one).",
    )
    sim_rate_s: float = Field(default=1.0, gt=0)
    state_dt_s: float = Field(
        default=30.0, gt=0, description="Max step duration: sampling interval of the 'states' table."
    )


class Features(_Strict):
    """One flag per framework requirement (point 3). All off = point-1 behaviour."""

    round_env: bool = False  # R1
    cells: bool = False  # R2
    joint_plan: bool = False  # R3
    ground_reward: bool = False  # R4
    nonstationarity: bool = False  # R5
    emergency: bool = False  # R6


class Viz(_Strict):
    vizard: bool = False


class ScenarioConfig(_Strict):
    schema_version: Literal[1] = SCHEMA_VERSION
    name: str
    seed: int = Field(default=0, ge=0)
    horizon: Horizon
    constellation: Constellation
    satellite: Satellite
    ground: Ground
    cells: Cells
    discretization: Discretization
    simulation: Simulation = Simulation()
    features: Features = Features()
    viz: Viz = Viz()

    @property
    def n_satellites(self) -> int:
        c = self.constellation
        return c.n_planes * c.sats_per_plane if isinstance(c, WalkerDelta) else len(c.orbits)
