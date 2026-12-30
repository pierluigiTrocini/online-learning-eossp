"""Learners: score maps with an update (A25), §8.3 of the formulation.

``select`` returns one score per task of the round; the plan is the answer of the common
oracle. When the quality is hidden (``quality_known: false``) the round problem has no w_p and
every learner uses ρ_p in its place, so ``priority_quality`` coincides with ``priority``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np

from eosol.core.outcomes import Feedback, OutcomeModel
from eosol.core.plan import RoundProblem


class Learner(Protocol):
    name: str

    def select(self, problem: RoundProblem) -> np.ndarray:
        """s_t: one score per task of the round."""
        ...

    def update(self, feedback: Sequence[Feedback]) -> None:
        """Receive F_t, the feedback arrived before the round."""
        ...


def known_weight(problem: RoundProblem) -> np.ndarray:
    """w_p, or ρ_p when the quality is hidden."""
    return problem.priority if problem.weight is None else problem.weight


class _Memoryless:
    """Base of the references that learn nothing."""

    def update(self, feedback: Sequence[Feedback]) -> None:
        pass


class KnownTheta(_Memoryless):
    """π*: scores μ_p = w_p·θ_c(p),t (A9), (A19).

    THE ONLY LEARNER THAT READS THE TRUE MODEL, through an explicit argument. It uses the true
    w_p even when the quality is hidden from the others. With a greedy oracle, and because it
    is myopic, it is not an upper bound: the regret of a learner may be negative.
    """

    name = "known_theta"

    def __init__(self, true_model: OutcomeModel) -> None:
        self._model = true_model

    def select(self, problem: RoundProblem) -> np.ndarray:
        return self._model.mean_reward(problem.priority, problem.tasks.off_nadir_deg, problem.cell, problem.t)


class Priority(_Memoryless):
    """ρ_p: ignores both clouds and viewing angle."""

    name = "priority"

    def select(self, problem: RoundProblem) -> np.ndarray:
        return problem.priority.copy()


class PriorityQuality(_Memoryless):
    """w_p: knows everything but the clouds. The fair reference for the value of learning."""

    name = "priority_quality"

    def select(self, problem: RoundProblem) -> np.ndarray:
        return known_weight(problem).copy()


class RandomScores(_Memoryless):
    """Uniform scores in (0, 1]: control."""

    name = "random"

    def __init__(self, rng: np.random.Generator) -> None:
        self._rng = rng

    def select(self, problem: RoundProblem) -> np.ndarray:
        return 1.0 - self._rng.uniform(size=len(problem))


class ClassStatistics:
    """Sufficient statistics of the stationary case: n_c observed outcomes, S_c clear skies.

    Every observed Z counts, duplicates included (§5.5); a task that was not executed does not.
    """

    def __init__(self, n_classes: int) -> None:
        self.n = np.zeros(n_classes)
        self.s = np.zeros(n_classes)

    def update(self, feedback: Sequence[Feedback]) -> None:
        for f in feedback:
            if f.clear_sky is not None:
                self.n[f.cell] += 1
                self.s[f.cell] += f.clear_sky


class ThompsonSampling:
    """w_p·θ̃_c with θ̃_c ~ Beta(α_c + S_c, β_c + n_c − S_c) (A14), one draw per class and round.

    It only exercises the pipeline: the algorithms of the thesis are chosen elsewhere.
    """

    name = "thompson"

    def __init__(self, alpha: np.ndarray, beta: np.ndarray, rng: np.random.Generator) -> None:
        self.alpha, self.beta, self._rng = np.asarray(alpha, dtype=float), np.asarray(beta, dtype=float), rng
        self.stats = ClassStatistics(len(self.alpha))

    def update(self, feedback: Sequence[Feedback]) -> None:
        self.stats.update(feedback)

    def select(self, problem: RoundProblem) -> np.ndarray:
        theta = self._rng.beta(self.alpha + self.stats.s, self.beta + self.stats.n - self.stats.s)
        return known_weight(problem) * theta[problem.cell]


class UCB:
    """w_p·min(1, S_c/n_c + √(1.5·ln t / n_c)); the index of a class never observed is 1.

    It only exercises the pipeline. The constant 1.5 is a common value, not a choice of the thesis.
    """

    name = "ucb"

    def __init__(self, n_classes: int) -> None:
        self.stats = ClassStatistics(n_classes)

    def update(self, feedback: Sequence[Feedback]) -> None:
        self.stats.update(feedback)

    def index(self, t: int) -> np.ndarray:
        n = np.maximum(self.stats.n, 1.0)
        return np.where(self.stats.n > 0, np.minimum(1.0, self.stats.s / n + np.sqrt(1.5 * np.log(t) / n)), 1.0)

    def select(self, problem: RoundProblem) -> np.ndarray:
        return known_weight(problem) * self.index(problem.t)[problem.cell]
