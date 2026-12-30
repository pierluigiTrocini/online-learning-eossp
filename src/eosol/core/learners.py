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


class WindowStatistics:
    """Observations (s, c, Z) of the last W rounds: n_c outcomes and S_c clear skies per class.

    s is the round of execution, not of arrival: at round t an outcome counts if t − s ≤ W, so
    it leaves the window at round s + W + 1 whatever its delay. Every observed Z counts; a task
    that was not executed does not.

    Args:
        n_classes: K.
        window: W in rounds; ``None`` = no window.
    """

    def __init__(self, n_classes: int, window: int | None = None) -> None:
        self.n_classes, self.window = n_classes, window
        self._rounds: dict[int, np.ndarray] = {}  # s → array (2, K): outcomes and clear skies

    def update(self, feedback: Sequence[Feedback]) -> None:
        for f in feedback:
            if f.clear_sky is not None:
                x = self._rounds.setdefault(f.round, np.zeros((2, self.n_classes)))
                x[:, f.cell] += 1, f.clear_sky

    def counts(self, t: int) -> tuple[np.ndarray, np.ndarray]:
        """n and S in the window of round ``t``. It does not change the state."""
        n, s = sum((x for r, x in self._rounds.items() if self.window is None or t - r <= self.window), np.zeros((2, self.n_classes)))
        return n, s


class ThompsonSampling:
    """w_p·θ̃_c with θ̃_c ~ Beta(α_c + S_c, β_c + n_c − S_c) (A14), one draw per class and round.

    n_c and S_c are those of the window: outside it the class goes back to its prior.

    Args:
        alpha: α_c of the prior (A13), one per class.
        beta: β_c of the prior.
        rng: Generator of the ``policy`` stream.
        window: W in rounds; ``None`` = no window, for a constant θ.
    """

    name = "thompson"

    def __init__(self, alpha: np.ndarray, beta: np.ndarray, rng: np.random.Generator, window: int | None) -> None:
        self.window = window
        self.alpha, self.beta, self._rng = np.asarray(alpha, dtype=float), np.asarray(beta, dtype=float), rng
        self.stats = WindowStatistics(len(self.alpha), window)

    def update(self, feedback: Sequence[Feedback]) -> None:
        self.stats.update(feedback)

    def select(self, problem: RoundProblem) -> np.ndarray:
        n, s = self.stats.counts(problem.t)
        theta = self._rng.beta(self.alpha + s, self.beta + n - s)
        return known_weight(problem) * theta[problem.cell]


class UCB:
    """Combinatorial UCB with a sliding window: the main algorithm of the thesis.

        index_c = 1                                                          if n_c = 0
        index_c = min(1, S_c/n_c + √(ξ·ln(max(2, min(t, W)))/n_c))           otherwise
        score_p = w_p·index_c(p)

    n_c and S_c are those of the window; the oracle turns the scores into a plan.

    Args:
        n_classes: K.
        window: W in rounds; ``None`` = no window, for a constant θ.
        xi: ξ, width of the bonus.
    """

    name = "ucb"

    def __init__(self, n_classes: int, window: int | None, xi: float) -> None:
        self.window, self.xi = window, xi
        self.stats = WindowStatistics(n_classes, window)

    def update(self, feedback: Sequence[Feedback]) -> None:
        self.stats.update(feedback)

    def index(self, t: int) -> np.ndarray:
        """Optimistic estimate of θ_c in round ``t``, one per class."""
        n, s = self.stats.counts(t)
        seen, length = np.maximum(n, 1.0), max(2, t if self.window is None else min(t, self.window))
        return np.where(n > 0, np.minimum(1.0, s / seen + np.sqrt(self.xi * np.log(length) / seen)), 1.0)

    def select(self, problem: RoundProblem) -> np.ndarray:
        return known_weight(problem) * self.index(problem.t)[problem.cell]
