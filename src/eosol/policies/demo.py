"""Demonstration policies for point 1: they only make episodes run (not regret baselines).

A policy maps a BSK-RL satellite that needs a new task to an action index
(see :mod:`eosol.sim.satellites`).
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from eosol.sim.satellites import ACTION_CHARGE, ACTION_DOWNLINK, ACTION_IMAGE_OFFSET


class DemoPolicy(Protocol):
    name: str

    def act(self, satellite, sim_time: float) -> int: ...


def ground_station_visible(satellite, sim_time: float) -> str | None:
    """Name of a ground station currently in view, or ``None``."""
    for opp in satellite.upcoming_opportunities:
        if opp["type"] == "ground_station" and opp["window"][0] <= sim_time <= opp["window"][1]:
            return str(opp["object"]).removeprefix("GroundStation")  # BSK-RL ModelTag = "GroundStation" + name
    return None


class RandomPolicy:
    """Uniformly random valid action, from the ``policy`` stream."""

    name = "random"

    def __init__(self, rng: np.random.Generator, n_ahead_image: int) -> None:
        self.rng = rng
        self.n_actions = ACTION_IMAGE_OFFSET + n_ahead_image

    def act(self, satellite, sim_time: float) -> int:
        return int(self.rng.integers(self.n_actions))


class GreedyPolicy:
    """Highest-priority upcoming target; downlink when a station is visible and memory is full enough.

    Args:
        n_ahead_image: Size of the Image action (upcoming targets considered).
        downlink_threshold: Memory fraction above which a visible station triggers a downlink.
        charge_threshold: Battery fraction below which the satellite charges.
        lookahead_s: Only targets whose window opens within this time compete on priority;
            otherwise the earliest-closing target is taken (avoids waiting for far windows).
    """

    name = "greedy"

    def __init__(
        self, n_ahead_image: int, downlink_threshold: float = 0.1, charge_threshold: float = 0.25, lookahead_s: float = 120.0
    ) -> None:
        self.n_ahead_image = n_ahead_image
        self.lookahead_s = lookahead_s
        self.downlink_threshold = downlink_threshold
        self.charge_threshold = charge_threshold

    def act(self, satellite, sim_time: float) -> int:
        dyn = satellite.dynamics
        if dyn.battery_charge_fraction < self.charge_threshold:
            return ACTION_CHARGE
        if dyn.storage_level_fraction > self.downlink_threshold and ground_station_visible(satellite, sim_time):
            return ACTION_DOWNLINK
        opps = satellite.find_next_opportunities(n=self.n_ahead_image, types="target")
        if not opps:
            return ACTION_CHARGE
        soon = [k for k, o in enumerate(opps) if o["window"][0] <= sim_time + self.lookahead_s]
        if not soon:
            return ACTION_IMAGE_OFFSET  # earliest-closing upcoming target
        k = max(soon, key=lambda k: (opps[k]["object"].priority, -k))  # ties: earliest
        return ACTION_IMAGE_OFFSET + k


def make_policy(name: str, rng: np.random.Generator, n_ahead_image: int) -> DemoPolicy:
    if name == "random":
        return RandomPolicy(rng, n_ahead_image)
    if name == "greedy":
        return GreedyPolicy(n_ahead_image)
    raise ValueError(f"unknown policy {name!r} (random | greedy)")
