"""Outcomes of the executed tasks: Z, ξ, Q, S and the reward (A7)-(A9), (A17), (A27).

    Z_p = 1[U_p < θ_c(p),t]        Q_p = q(φ_p)·ξ_p        q(φ) = cos²φ
    S_p = Z_p·1[Q_p ≥ q_acc]       r_p = ρ_p·S_p·Q_p, or 0 if the target is already in D*_t

U_p and ξ_p depend only on the seed and on the task id (common random numbers): two learners,
and the simulator, see the same realization. With q_acc = 0 a success is a clear sky.

With a cloud correlation ρ > 0 the tasks of one class in one round share their weather: Z_p is
drawn with θ̃_c,t ~ Beta(κ'θ, κ'(1 − θ)), κ' = 1/ρ − 1, in place of θ_c,t. Then E[Z] = θ and ρ is
the correlation of two of those Z. Classes and rounds stay independent of each other. Means,
regret and π* always use θ.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import betaincc, betaincinv

from eosol.config.models import Outcomes
from eosol.core.theta import ThetaProcess
from eosol.seeding import SeedManager

OBSERVED, NOT_EXECUTED = "observed", "not_executed"


@dataclass(frozen=True)
class Feedback:
    """Feedback of one task (A15): what reaches the ground, and nothing else."""

    task_id: str
    round: int  # s: round in which the task was planned
    cell: int  # c(p)
    status: str  # OBSERVED, or NOT_EXECUTED (physical divergence: θ must not be updated)
    clear_sky: int | None  # Z
    quality: float | None  # Z·Q
    controlled: bool = True  # False in the rounds of the emergency channel


@dataclass(frozen=True)
class Outcome:
    clear_sky: int  # Z
    quality: float  # Q, also defined under clouds
    success: int  # S (A27)


class QualityModel:
    """Known part of the model: q(·), ν and the weight w_p. No seed and no θ."""

    def __init__(self, cfg: Outcomes) -> None:
        self.cfg = cfg
        self._a, self._b = cfg.kappa * cfg.nu, cfg.kappa * (1.0 - cfg.nu)

    @staticmethod
    def degradation(off_nadir_deg: np.ndarray) -> np.ndarray:
        """q(φ) = cos²φ."""
        return np.cos(np.radians(off_nadir_deg)) ** 2

    def noise(self, u: float) -> float:
        """ξ from a uniform ``u``."""
        return self.cfg.nu if self.cfg.noise == "constant" else float(betaincinv(self._a, self._b, u))

    def weight(self, priority: np.ndarray, off_nadir_deg: np.ndarray) -> np.ndarray:
        """w_p, with μ_p = w_p·θ_c(p) (A9).

        w_p = ρ·q·E[ξ·1(q·ξ ≥ q_acc)]. For ξ ~ Beta(a, b) the expectation is
        ν·P(ξ' ≥ q_acc/q) with ξ' ~ Beta(a+1, b); it is ν when q_acc = 0.
        """
        q = self.degradation(off_nadir_deg)
        x = np.minimum(self.cfg.q_acc / np.maximum(q, 1e-300), 1.0)
        accepted = (x <= self.cfg.nu).astype(float) if self.cfg.noise == "constant" else betaincc(self._a + 1.0, self._b, x)
        return priority * q * self.cfg.nu * accepted


class OutcomeModel:
    """True model: draws the outcomes. Never handed to a learner, except π*."""

    def __init__(self, cfg: Outcomes, seeds: SeedManager, theta: ThetaProcess) -> None:
        self.quality, self.theta, self._seeds = QualityModel(cfg), theta, seeds
        self._weather: dict[tuple[int, int], float] = {}  # (round, class) -> θ̃

    def _clear_probability(self, cell: int, t: int) -> float:
        """θ_c,t, or θ̃_c,t with correlated clouds: a function of seed, class and round only."""
        theta, rho = float(self.theta.theta(t)[cell]), self.quality.cfg.cloud_correlation
        if rho == 0 or theta in (0.0, 1.0):  # with θ = 0 or 1 there is nothing to correlate
            return theta
        key = int(t), int(cell)
        if key not in self._weather:
            k = 1.0 / rho - 1.0
            self._weather[key] = float(betaincinv(k * theta, k * (1.0 - theta), self._seeds.uniform_for("cloud_field", f"c{key[1]}|{key[0]}")))
        return self._weather[key]

    def realize(self, task_id: str, cell: int, off_nadir_deg: float, t: int) -> Outcome:
        """Outcome of a task executed in round ``t``. ``task_id`` must be a built-in ``str``."""
        z = int(self._seeds.uniform_for("clouds", task_id) < self._clear_probability(cell, t))
        q = float(self.quality.degradation(off_nadir_deg)) * self.quality.noise(self._seeds.uniform_for("noise", task_id))
        return Outcome(z, q, int(z and q >= self.quality.cfg.q_acc))

    def mean_reward(self, priority: np.ndarray, off_nadir_deg: np.ndarray, cell: np.ndarray, t: int) -> np.ndarray:
        """μ_p of a target not served yet (A9)."""
        return self.quality.weight(priority, off_nadir_deg) * self.theta.theta(t)[cell]
