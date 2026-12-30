"""Clear-sky probabilities θ_t of the classes, unknown to the learner: (A11)-(A13).

One process for the abstract level and the simulator. With the same seed and prior both see
the same θ.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from scipy.special import betaincinv, expit, logit

from eosol.config.models import NonStationarity, Outcomes
from eosol.seeding import SeedManager


class ThetaProcess(Protocol):
    def theta(self, t: int) -> np.ndarray:
        """θ_t, one probability per class, for the round ``t`` (1-based)."""
        ...


def prior_parameters(cfg: Outcomes, n_classes: int) -> tuple[np.ndarray, np.ndarray]:
    """α and β of the Beta prior (A13), one per class."""
    out = []
    for x in (cfg.prior_alpha, cfg.prior_beta):
        if isinstance(x, list) and len(x) != n_classes:
            raise ValueError(f"the prior has {len(x)} values for K = {n_classes} classes")
        out.append(np.broadcast_to(np.asarray(x, dtype=float), (n_classes,)).copy())
    return out[0], out[1]


def draw_theta(cfg: Outcomes, seeds: SeedManager, n_classes: int, draw: int = 0) -> np.ndarray:
    """θ_c ~ Beta(α_c, β_c), from one uniform per class of the ``theta`` stream.

    The value of a class does not depend on K. ``draw`` numbers successive draws of a class.
    """
    a, b = prior_parameters(cfg, n_classes)
    u = np.array([seeds.uniform_for("theta", f"c{c}|{draw}") for c in range(n_classes)])
    return betaincinv(a, b, u)


class StationaryTheta:
    """θ constant over the episode."""

    def __init__(self, values: np.ndarray) -> None:
        self.values = np.array(values, dtype=float)
        self.values.setflags(write=False)

    def theta(self, t: int) -> np.ndarray:
        return self.values


class VaryingTheta:
    """θ given round by round.

    Args:
        path: Array (H, K); row t − 1 is θ_t.
    """

    def __init__(self, path: np.ndarray) -> None:
        self.path = np.array(path, dtype=float)
        self.path.setflags(write=False)

    def theta(self, t: int) -> np.ndarray:
        if not 1 <= t <= len(self.path):
            raise ValueError(f"round {t} outside 1..{len(self.path)}")
        return self.path[t - 1]

    @property
    def variation(self) -> float:
        """Σ_t ‖θ_t − θ_{t−1}‖∞, the left side of (A12)."""
        return float(np.abs(np.diff(self.path, axis=0)).max(axis=1, initial=0.0).sum())


def _piecewise(cfg: Outcomes, n_changes: int, seeds: SeedManager, n_classes: int, n_rounds: int) -> VaryingTheta:
    """(A11): L distinct rounds in 2..H, a new draw from the prior for every class at each one."""
    rng = seeds.generator_for("theta", "changes")
    tau = np.sort(rng.choice(np.arange(2, n_rounds + 1), size=n_changes, replace=False))
    segment = np.searchsorted(tau, np.arange(1, n_rounds + 1), side="right")
    draws = np.stack([draw_theta(cfg, seeds, n_classes, draw=r) for r in range(n_changes + 1)])
    return VaryingTheta(draws[segment])


def _drift(cfg: Outcomes, budget: float, step: float, seeds: SeedManager, n_classes: int, n_rounds: int) -> VaryingTheta:
    """(A12): random walk on logit θ. If it varies more than V_H, its distance from θ_1 is
    shrunk by one factor for all rounds and classes: the variation becomes exactly V_H and
    every value stays between θ_1 and the walk, hence in [0, 1]."""
    first = draw_theta(cfg, seeds, n_classes)
    steps = np.stack([seeds.generator_for("theta", f"drift|{c}").normal(0.0, step, n_rounds - 1) for c in range(n_classes)], axis=1)
    walk = expit(logit(np.clip(first, 1e-9, 1 - 1e-9)) + np.vstack([np.zeros(n_classes), np.cumsum(steps, axis=0)]))
    walk[0] = first
    total = VaryingTheta(walk).variation
    return VaryingTheta(walk if total <= budget else first + (walk - first) * (budget / total))


def make_theta(outcomes: Outcomes, change: NonStationarity | None, seeds: SeedManager, n_classes: int, n_rounds: int) -> ThetaProcess:
    """θ process of an episode. Every mode starts from the θ_1 of the stationary one."""
    if change is None or change.theta == "stationary":
        return StationaryTheta(draw_theta(outcomes, seeds, n_classes))
    if change.theta == "piecewise":
        return _piecewise(outcomes, change.n_changes, seeds, n_classes, n_rounds)
    return _drift(outcomes, change.variation_budget, change.drift_step, seeds, n_classes, n_rounds)
