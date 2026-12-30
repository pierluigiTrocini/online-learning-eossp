"""Pydantic models of the abstract experiments (``configs/online/*.yaml``)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, model_validator

from eosol.config.models import Outcomes, Satellite, _Strict


class SyntheticInstance(_Strict):
    """Synthetic instance: a flat Earth flown over at constant speed. All values are neutral.

    The platform section is the one of the simulator scenarios; its BSK-RL fields are unused.
    """

    n_satellites: int = Field(default=2, gt=0, description="J")
    n_classes: int = Field(default=8, gt=0, description="K: abstract classes, without latitude and longitude.")
    n_rounds: int = Field(default=200, gt=0, description="H")
    period_s: float = Field(default=5615.0, gt=0, description="Π [s]")
    lit_s: float = Field(default=2800.0, gt=0, description="Illuminated part of a round [s].")
    cells_per_pass: int = Field(default=4, gt=0, description="Distinct classes flown over in one round.")
    p_visible: float = Field(default=0.5, gt=0, le=1, description="Probability that an open target of those classes is visible.")
    arrivals_per_round: int = Field(default=24, gt=0)
    lifetime_rounds: float = Field(default=10.0, gt=0, description="b_i − a_i in rounds.")
    altitude_km: float = Field(default=450.0, gt=0, description="h")
    ground_speed_km_s: float = Field(default=7.06, gt=0, description="v")
    delta_s: float = Field(default=10.0, ge=1, description="δ [s] (A1), whole seconds.")
    satellite: Satellite

    @model_validator(mode="after")
    def _consistent(self) -> SyntheticInstance:
        if self.lit_s > self.period_s:
            raise ValueError("lit_s cannot exceed period_s")
        if self.cells_per_pass > self.n_classes:
            raise ValueError("cells_per_pass cannot exceed n_classes")
        if not self.delta_s.is_integer():
            raise ValueError("delta_s must be a whole number of seconds (task ids use it)")
        return self


class OnlineConfig(_Strict):
    """One experiment: how the instances are built and what runs on them."""

    schema_version: Literal[1] = 1
    name: str
    instance: SyntheticInstance
    outcomes: Outcomes = Outcomes()


def load_online_config(path: str | Path) -> OnlineConfig:
    with Path(path).open(encoding="utf-8") as f:
        return OnlineConfig.model_validate(yaml.safe_load(f))
