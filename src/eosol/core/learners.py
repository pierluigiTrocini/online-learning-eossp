"""Learners: score maps with an update (A25), §8.3 of the formulation.

``select`` returns one score per task of the round; the plan is the answer of the common
oracle. When the quality is hidden (``quality_known: false``) the round problem has no w_p and
every learner uses ρ_p in its place, so ``priority_quality`` coincides with ``priority``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from scipy.special import betaincinv

from eosol.config.models import LearnerSpec, Outcomes
from eosol.core.outcomes import Feedback, OutcomeModel
from eosol.core.plan import RoundProblem
from eosol.core.theta import prior_parameters
from eosol.seeding import SeedManager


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

    def dump(self, t: int) -> list[list[int]]:
        """Rows (age t − s, class, outcomes, clear skies) of the window of round ``t``."""
        return [
            [t - r, c, int(x[0, c]), int(x[1, c])]
            for r, x in sorted(self._rounds.items()) if self.window is None or t - r <= self.window
            for c in np.flatnonzero(x[0]).tolist()
        ]

    def restore(self, rows: Sequence[Sequence[int]], t: int) -> None:
        """Replace the content with the rows of :meth:`dump`, as seen from round ``t``."""
        self._rounds = {}
        for age, c, n, s in rows:
            self._rounds.setdefault(t - age, np.zeros((2, self.n_classes)))[:, c] = n, s


@dataclass(frozen=True)
class Inspection:
    """What a learner believes in a round, one value per class. It contains nothing about the true θ.

    index = estimate + bonus. Where they are not defined the values are NaN, which is not an
    estimate of 0. ``low`` and ``high`` say how uncertain the estimate is, always in [0, 1]; each
    learner defines them in its own way.
    """

    n: np.ndarray  # outcomes in the window
    s: np.ndarray  # clear skies in the window
    estimate: np.ndarray
    bonus: np.ndarray
    index: np.ndarray  # multiplies w_p in the score
    low: np.ndarray
    high: np.ndarray


class _Windowed:
    """What UCB and Thompson sampling share: window, inspection and saved state."""

    name: str
    stats: WindowStatistics
    _rng: np.random.Generator | None = None

    def update(self, feedback: Sequence[Feedback]) -> None:
        self.stats.update(feedback)

    def params(self) -> dict[str, Any]:
        """Parameters of the algorithm, as JSON values."""
        raise NotImplementedError

    def state_dict(self, t: int) -> dict[str, Any]:
        """State before the decision of round ``t``, as JSON values.

        The observations are stored with their age, so the state can be loaded at another round.
        """
        return dict(
            learner=self.name, params=self.params(), n_classes=self.stats.n_classes, observations=self.stats.dump(t),
            rng=None if self._rng is None else self._rng.bit_generator.state,
        )

    def load_state_dict(self, state: dict[str, Any], t: int, restore_rng: bool = True) -> None:
        """Replace the state with a saved one, as if it had been saved at round ``t``.

        Args:
            state: Result of :meth:`state_dict`, of a learner with the same name, K and parameters.
            t: Round about to be decided.
            restore_rng: Also restore the random generator: needed to resume an episode. False
                keeps the current one, for a new episode that starts from what was learned.
        """
        mine = dict(learner=self.name, params=self.params(), n_classes=self.stats.n_classes)
        wrong = [f"{k}: saved {state.get(k)!r}, expected {v!r}" for k, v in mine.items() if state.get(k) != v]
        if wrong:
            raise ValueError("the saved state belongs to another learner; " + "; ".join(wrong))
        self.stats.restore(state["observations"], t)
        if restore_rng and self._rng is not None:
            self._rng.bit_generator.state = state["rng"]


class ThompsonSampling(_Windowed):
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
        self._draw: tuple[int, np.ndarray] | None = None  # round and θ̃ of the last draw

    def params(self) -> dict[str, Any]:
        return dict(window=self.window, alpha=self.alpha.tolist(), beta=self.beta.tolist())

    def inspect(self, t: int) -> Inspection:
        """Estimate = posterior mean, index = θ̃ drawn in round ``t``, NaN if nothing was drawn.

        It never draws: the next rounds do not change. ``low`` and ``high`` are the 90% credible
        interval of the posterior, from its 5th to its 95th percentile.
        """
        n, s = self.stats.counts(t)
        mean = (self.alpha + s) / (self.alpha + self.beta + n)
        index = self._draw[1].copy() if self._draw is not None and self._draw[0] == t else np.full(len(n), np.nan)
        low, high = (betaincinv(self.alpha + s, self.beta + n - s, q) for q in (0.05, 0.95))
        return Inspection(n, s, mean, index - mean, index, low, high)

    def select(self, problem: RoundProblem) -> np.ndarray:
        n, s = self.stats.counts(problem.t)
        theta = self._rng.beta(self.alpha + s, self.beta + n - s)
        self._draw = (problem.t, theta)
        return known_weight(problem) * theta[problem.cell]


class UCB(_Windowed):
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

    def params(self) -> dict[str, Any]:
        return dict(window=self.window, xi=self.xi)

    def inspect(self, t: int) -> Inspection:
        """Estimate = S/n; the bonus is what the index adds to it after the cut at 1. Both are NaN
        for a class without outcomes in the window, whose index is 1.

        ``low`` and ``high`` are S/n ± √(ξ·ln(·)/n), and [0, 1] for such a class. ξ is tuned for the
        regret: they are not a confidence interval with a known level."""
        n, s = self.stats.counts(t)
        index, mean = self.index(t), np.divide(s, n, out=np.full(len(n), np.nan), where=n > 0)
        low = np.where(n > 0, np.maximum(0.0, s / np.maximum(n, 1.0) - self._radius(n, t)), 0.0)
        return Inspection(n, s, mean, index - mean, index, low, index)

    def _radius(self, n: np.ndarray, t: int) -> np.ndarray:
        """√(ξ·ln(max(2, min(t, W)))/n), with n = 1 where nothing was observed."""
        length = max(2, t if self.window is None else min(t, self.window))
        return np.sqrt(self.xi * np.log(length) / np.maximum(n, 1.0))

    def index(self, t: int) -> np.ndarray:
        """Optimistic estimate of θ_c in round ``t``, one per class."""
        n, s = self.stats.counts(t)
        return np.where(n > 0, np.minimum(1.0, s / np.maximum(n, 1.0) + self._radius(n, t)), 1.0)

    def select(self, problem: RoundProblem) -> np.ndarray:
        return known_weight(problem) * self.index(problem.t)[problem.cell]


def make_learner(spec: LearnerSpec, outcomes: Outcomes, n_classes: int, seeds: SeedManager) -> Learner:
    """Learner described by ``spec``. π* is not built here: it needs the true model.

    The random numbers come from the ``policy`` stream and depend on the kind, not on the label:
    a new label does not change the results.
    """
    if spec.kind == "ucb":
        return UCB(n_classes, spec.window, spec.xi)
    if spec.kind == "thompson":
        return ThompsonSampling(*prior_parameters(outcomes, n_classes), seeds.generator_for("policy", spec.kind), spec.window)
    if spec.kind == "random":
        return RandomScores(seeds.generator_for("policy", spec.kind))
    return Priority() if spec.kind == "priority" else PriorityQuality()
