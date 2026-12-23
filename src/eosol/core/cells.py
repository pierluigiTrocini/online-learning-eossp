"""Lat/lon cell grid of side γ (A6), target generation per cell and request arrivals.

The cell of a target is its class c. This module does not import BSK-RL.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from eosol.config.models import Arrivals, Cells
from eosol.seeding import SeedManager


@dataclass(frozen=True)
class Cell:
    """Cell ``cell_id`` covering [lat0, lat0+γ) x [lon0, lon0+γ)."""

    cell_id: int
    lat0: float
    lon0: float
    gamma: float

    @property
    def class_id(self) -> int:
        """Class c of the cell (one class per cell, A6)."""
        return self.cell_id


@dataclass(frozen=True)
class TargetSpec:
    """A target i with stable identity. Priority ρ is in [0, 1).

    The request exists from ``arrival_s`` (a_i) to ``deadline_s`` (b_i, ``None`` = never expires).
    """

    target_id: str
    cell_id: int
    lat_deg: float
    lon_deg: float
    priority: float
    arrival_s: float = 0.0
    deadline_s: float | None = None


class CellGrid:
    """Deterministic grid: ids grow west→east, then south→north (K = 180·360/γ²)."""

    def __init__(self, gamma_deg: float) -> None:
        self.gamma = float(gamma_deg)
        n_lat, n_lon = round(180 / self.gamma), round(360 / self.gamma)
        self.cells = [
            Cell(i * n_lon + j, -90.0 + i * self.gamma, -180.0 + j * self.gamma, self.gamma)
            for i in range(n_lat)
            for j in range(n_lon)
        ]

    @property
    def K(self) -> int:
        """Number of classes (cells)."""
        return len(self.cells)

    def cell_of(self, lat_deg: float, lon_deg: float) -> int:
        n_lon = round(360 / self.gamma)
        i = min(int((lat_deg + 90.0) // self.gamma), round(180 / self.gamma) - 1)
        j = min(int((lon_deg + 180.0) // self.gamma), n_lon - 1)
        return i * n_lon + j


def generate_targets(cfg: Cells, rng_targets: np.random.Generator, rng_priorities: np.random.Generator) -> list[TargetSpec]:
    """``targets_per_cell`` targets uniform in area inside each cell.

    Positions use the ``targets`` stream, priorities the ``priorities`` stream, so the
    two can be varied independently.
    """
    grid = CellGrid(cfg.gamma_deg)
    out = []
    for cell in grid.cells:
        s0, s1 = np.sin(np.radians(cell.lat0)), np.sin(np.radians(cell.lat0 + cell.gamma))
        for n in range(cfg.targets_per_cell):
            lat = float(np.degrees(np.arcsin(rng_targets.uniform(s0, s1))))
            lon = float(cell.lon0 + rng_targets.uniform(0.0, cell.gamma))
            out.append(TargetSpec(f"c{cell.cell_id:03d}-t{n}", cell.cell_id, lat, lon, float(rng_priorities.uniform())))
    return out


def with_arrivals(targets: list[TargetSpec], cfg: Arrivals, seeds: SeedManager, n_rounds: int, period_s: float) -> list[TargetSpec]:
    """Targets with exogenous arrival a_i and deadline b_i [s].

    A fraction ``cfg.initial_fraction`` (on average) is available from the start; the others
    arrive uniformly over the episode [0, TΠ). Each target uses its own uniform of the
    ``arrivals`` stream, so its arrival does not depend on the other targets.
    """
    p0, out = cfg.initial_fraction, []
    for tgt in targets:
        u = seeds.uniform_for("arrivals", tgt.target_id)
        a = 0.0 if u < p0 else round((u - p0) / (1.0 - p0) * n_rounds * period_s, 3)
        b = None if cfg.lifetime_rounds is None else round(a + cfg.lifetime_rounds * period_s, 3)
        out.append(replace(tgt, arrival_s=a, deadline_s=b))
    return out
