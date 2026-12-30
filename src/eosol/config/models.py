"""Pydantic models of the scenario YAML (implementation plan 01, §3.2).

Every scenario parameter lives in the YAML file; nothing scenario-specific is hard-coded.
Unknown keys are rejected (``extra="forbid"``) so that typos fail loudly.
The orbital geometry may follow a real constellation (SkySat scenarios); the platform
parameters (slew, memory, energy) are neutral and do not describe any real satellite.
"""

from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from eosol.epoch import parse_epoch
from eosol.geometry import R_EQ_M, keplerian_period

SCHEMA_VERSION = 1

#: Maximum relative difference between an orbital period and Π (homogeneous constellation).
PERIOD_TOLERANCE = 0.01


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
    raan_deg: float | None = Field(default=None, description="RAAN; 0 if neither this nor ltdn_h is given.")
    ltdn_h: float | None = Field(
        default=None,
        ge=0,
        lt=24,
        description="Local mean time of the descending node [h]; with the epoch date it fixes the RAAN.",
    )
    arg_periapsis_deg: float = 0.0
    true_anomaly_deg: float = 0.0

    @model_validator(mode="after")
    def _one_raan(self) -> "KeplerianElements":
        if self.raan_deg is not None and self.ltdn_h is not None:
            raise ValueError("give either raan_deg or ltdn_h, not both")
        return self


class ExplicitConstellation(_Strict):
    type: Literal["explicit"]
    orbits: list[KeplerianElements] = Field(min_length=1)


Constellation = Annotated[Union[WalkerDelta, ExplicitConstellation], Field(discriminator="type")]


class Slew(_Strict):
    """Transition time ΔT = ΔV + ΔS of the abstract model (A2). Not used by BSK-RL physics.

    ΔV is the bang-bang slew with ω and α. ``scripts/calibrate_slew.py`` fits the values on
    BSK-RL and proposes the margin.
    """

    omega_max_deg_s: float = Field(gt=0)
    alpha_max_deg_s2: float = Field(gt=0)
    settle_s: float = Field(default=50.0, ge=0, description="ΔS [s]: stabilization time.")
    margin_s: float = Field(default=0.0, ge=0, description="Safety margin [s] added to ΔT.")


class Satellite(_Strict):
    """Defaults shared by all satellites."""

    observation_s: float = Field(default=10.0, gt=0, description="d_p [s]: duration of an observation (A1).")
    memory_budget: float = Field(default=10.0, gt=0, description="M^C [images]: per-orbit memory budget (12).")
    memory_rate: float = Field(default=0.1, gt=0, description="M^I [images/s]: memory per unit of imaging time.")
    energy_budget: float = Field(default=100e3, gt=0, description="E^C [J]: per-orbit energy budget (13).")
    imaging_power_w: float = Field(default=30.0, ge=0, description="E^I [W]: energy per unit of imaging time.")
    slew_power_w: float = Field(default=30.0, ge=0, description="E^M [W]: energy per unit of slew time.")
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
    max_delay_rounds: int = Field(default=3, ge=0, description="δ_max (A15). A later image is a physical divergence, worth 0.")
    check_rounds: int = Field(default=0, ge=0, description="Rounds of quality check on the ground, after the downlink.")

    @model_validator(mode="after")
    def _delays(self) -> "Ground":
        if self.check_rounds > self.max_delay_rounds:
            raise ValueError("check_rounds cannot exceed max_delay_rounds: no feedback would arrive in time")
        return self


class Cells(_Strict):
    """Lat/lon grid of side γ (A6): cells place the targets and are the classes c."""

    gamma_deg: float = Field(gt=0, le=90)
    targets_per_cell: int = Field(gt=0)

    @model_validator(mode="after")
    def _divides(self) -> "Cells":
        for span in (180.0, 360.0):
            if abs(span / self.gamma_deg - round(span / self.gamma_deg)) > 1e-9:
                raise ValueError("gamma_deg must divide both 180 and 360")
        return self

    @property
    def n_classes(self) -> int:
        """K."""
        return round(180.0 / self.gamma_deg) * round(360.0 / self.gamma_deg)


class Arrivals(_Strict):
    """Request flow: exogenous arrival a_i and deadline b_i of each target (neutral values).

    The defaults give a static catalogue: every target available from round 1, no deadline.
    """

    initial_fraction: float = Field(
        default=1.0, ge=0, le=1, description="Expected share of targets available from the start; the others arrive uniformly over the episode."
    )
    lifetime_rounds: float | None = Field(default=None, gt=0, description="b_i − a_i in rounds; omitted = no deadline.")


class Discretization(_Strict):
    delta_s: float = Field(gt=0, description="δ [s]: step of the discretized windows (A1).")


class Illumination(_Strict):
    """Daylight condition on the target; BSK-RL does not check it. Applied by the task catalogue (R2)."""

    min_sun_elev_deg: float = Field(default=10.0, ge=-90, lt=90, description="Minimum Sun elevation at the target.")


class Outcomes(_Strict):
    """Stochastic model of the outcomes (A7)-(A9), (A13), (A27). Neutral values."""

    nu: float = Field(default=0.9, gt=0, lt=1, description="ν = E[ξ]: mean of the sensor factor.")
    kappa: float = Field(default=50.0, gt=0, description="κ: ξ ~ Beta(κν, κ(1−ν)).")
    noise: Literal["beta", "constant"] = Field(default="beta", description="'constant': ξ = ν (control case).")
    q_acc: float = Field(default=0.0, ge=0, lt=1, description="q_acc (A27): minimum quality of a success; 0 = clear sky is enough.")
    quality_known: bool = Field(default=True, description="False hides q(·), ν and w_p from the learners.")
    prior_alpha: float | list[float] = Field(default=1.0, description="α_c (A13), common or one per class.")
    prior_beta: float | list[float] = Field(default=1.0, description="β_c (A13), common or one per class.")

    @model_validator(mode="after")
    def _positive_prior(self) -> "Outcomes":
        for x in (self.prior_alpha, self.prior_beta):
            if min(x if isinstance(x, list) else [x], default=0.0) <= 0:
                raise ValueError("prior parameters must be positive")
        return self


class Simulation(_Strict):
    epoch_utc: str = Field(
        default="2026 JAN 01 00:00:00.000 (UTC)",
        description="Fixed epoch (BSK-RL would otherwise draw a random one).",
    )
    sim_rate_s: float = Field(default=1.0, gt=0)
    state_dt_s: float = Field(
        default=30.0, gt=0, description="Max step duration: sampling interval of the 'states' table."
    )

    @field_validator("epoch_utc")
    @classmethod
    def _valid_epoch(cls, v: str) -> str:
        """Reject a bad epoch with the config, not in the middle of an episode."""
        parse_epoch(v)
        return v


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
    arrivals: Arrivals = Arrivals()
    discretization: Discretization
    illumination: Illumination = Illumination()
    outcomes: Outcomes = Outcomes()
    simulation: Simulation = Simulation()
    features: Features = Features()
    viz: Viz = Viz()

    @model_validator(mode="after")
    def _feature_dependencies(self) -> "ScenarioConfig":
        if self.features.cells and not self.features.round_env:
            raise ValueError("features.cells (task catalogue per round) needs features.round_env")
        if self.features.cells and (self.discretization.delta_s < 1 or not self.discretization.delta_s.is_integer()):
            raise ValueError("discretization.delta_s must be a whole number of seconds (task ids use it)")
        # each requirement builds on the previous ones
        needs = dict(joint_plan="cells", ground_reward="joint_plan", emergency="joint_plan", nonstationarity="ground_reward")
        for flag, other in needs.items():
            if getattr(self.features, flag) and not getattr(self.features, other):
                raise ValueError(f"features.{flag} needs features.{other}")
        return self

    @model_validator(mode="after")
    def _homogeneous(self) -> "ScenarioConfig":
        """One round duration Π for all satellites: periods within PERIOD_TOLERANCE of Π."""
        c = self.constellation
        altitudes = [c.altitude_km] if isinstance(c, WalkerDelta) else [o.altitude_km for o in c.orbits]
        periods = [keplerian_period(R_EQ_M + h * 1e3) for h in altitudes]
        ref = self.horizon.round_period_s or periods[0]
        for n, p in enumerate(periods):
            if abs(p - ref) > PERIOD_TOLERANCE * ref:
                raise ValueError(
                    f"orbit {n}: period {p:.1f} s differs from the round duration {ref:.1f} s "
                    f"by more than {PERIOD_TOLERANCE:.0%} (the constellation must be homogeneous)"
                )
        return self

    @property
    def n_satellites(self) -> int:
        c = self.constellation
        return c.n_planes * c.sats_per_plane if isinstance(c, WalkerDelta) else len(c.orbits)
