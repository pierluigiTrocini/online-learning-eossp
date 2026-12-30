"""Clear-sky probabilities θ_t of the classes, unknown to the learner: (A11)-(A13).

One process for the abstract level and the simulator. With the same seed and prior both see
the same θ.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from scipy.special import betaincinv

from eosol.config.models import Outcomes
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
