"""Pydantic models of the abstract experiments (``configs/online/*.yaml``)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, model_validator

from eosol.config.models import Emergency, NonStationarity, Outcomes, Satellite, _Strict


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


class StoredInstances(_Strict):
    """Instances already on disk, one folder ``seedNNN`` per seed (``scripts/extract_instances.py``).

    They hold the base priorities and budgets: ``nonstationarity`` is applied by the runner.
    """

    folder: Path
    n_rounds: int = Field(gt=0, description="H of the stored instances.")
    n_classes: int = Field(gt=0, description="K of the stored instances.")


class Exact(_Strict):
    """Comparisons with exact solvers. They do not change the results of the learners."""

    alpha_rounds: int = Field(default=0, ge=0, description="Rounds per seed, evenly spaced along π*, solved exactly to estimate α.")
    reference: bool = Field(default=False, description="Also run π* with the exact oracle on every round: gives the α-regret (A24). Small instances only.")
    clairvoyant: bool = Field(default=False, description="Compute V*_H (A22) for every seed. Small instances only.")
    time_limit_s: float = Field(default=60.0, gt=0, description="Limit of the solver [s]: for each round, and for the whole horizon of V*_H.")

    @model_validator(mode="after")
    def _needs_alpha(self) -> Exact:
        if self.reference and not self.alpha_rounds:
            raise ValueError("reference needs alpha_rounds > 0: the α-regret uses the estimated α")
        return self


LearnerName = Literal["priority", "priority_quality", "random", "thompson", "ucb"]


class OnlineConfig(_Strict):
    """One experiment: how the instances are built and what runs on them.

    Every seed gives one instance, one θ and one realization of the outcomes, common to all
    learners. The reference π* (``known_theta``) always runs and is not listed.
    """

    schema_version: Literal[1] = 1
    name: str
    n_seeds: int = Field(default=20, gt=0)
    first_seed: int = Field(default=0, ge=0)
    learners: list[LearnerName] = Field(default=["thompson", "ucb", "priority_quality", "priority", "random"], min_length=1)
    oracle: Literal["greedy"] = Field(default="greedy", description="One oracle for every learner, π* included.")
    instance: SyntheticInstance | StoredInstances
    outcomes: Outcomes = Outcomes()
    max_delay_rounds: int = Field(default=0, ge=0, description="δ_max (A15). δ_p is uniform in 0..δ_max and depends only on the task.")
    allow_in_flight: bool = Field(default=False, description="True keeps the targets with an outcome in flight available: the variant that measures the cost of excluding them.")
    per_round_regret: bool = Field(default=True, description="Solve every round again with the true μ_p, to compute the regret per round. It does not change plans or rewards.")
    nonstationarity: NonStationarity | None = Field(default=None, description="θ, priorities and E^C that change with the round; omitted = stationary.")
    emergency: Emergency | None = Field(default=None, description="Rounds whose plan is imposed; omitted = none.")
    exact: Exact = Exact()

    @model_validator(mode="after")
    def _check_changes(self) -> OnlineConfig:
        if self.exact.alpha_rounds > self.instance.n_rounds:
            raise ValueError("alpha_rounds cannot exceed n_rounds")
        if self.emergency is not None:
            self.emergency.check(self.instance.n_rounds)
        if self.nonstationarity is not None:
            self.nonstationarity.check(self.instance.n_rounds, self.instance.n_classes)
        return self

    @model_validator(mode="after")
    def _unique_learners(self) -> OnlineConfig:
        if len(set(self.learners)) != len(self.learners):
            raise ValueError("learners must be unique")
        return self


def load_online_config(path: str | Path) -> OnlineConfig:
    with Path(path).open(encoding="utf-8") as f:
        return OnlineConfig.model_validate(yaml.safe_load(f))
