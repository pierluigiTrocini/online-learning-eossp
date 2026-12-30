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
