"""Demonstration policies that return a joint plan (``features.joint_plan``).

Same names as the demo policies, but the action is a whole plan: scores for the common greedy
oracle. They are not regret baselines; the learners live in :mod:`eosol.core.learners`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np

from eosol.core.oracles import GreedyOracle
from eosol.core.outcomes import Feedback
from eosol.core.plan import Plan, RoundProblem


class PlanPolicy(Protocol):
    name: str

    def plan(self, problem: RoundProblem) -> Plan: ...

    def update(self, feedback: Sequence[Feedback]) -> None: ...


class GreedyPlans:
    """Scores w_p (ρ_p when the quality is hidden): no knowledge of the clouds."""

    name = "greedy"

    def __init__(self) -> None:
        self._oracle = GreedyOracle()

    def plan(self, problem: RoundProblem) -> Plan:
        return self._oracle.solve(problem.priority if problem.weight is None else problem.weight, problem)

    def update(self, feedback: Sequence[Feedback]) -> None:
        pass


class RandomPlans(GreedyPlans):
    """Uniform scores, from the ``policy`` stream."""

    name = "random"

    def __init__(self, rng: np.random.Generator) -> None:
        super().__init__()
        self._rng = rng

    def plan(self, problem: RoundProblem) -> Plan:
        return self._oracle.solve(1.0 - self._rng.uniform(size=len(problem)), problem)


def make_plan_policy(name: str, rng: np.random.Generator) -> PlanPolicy:
    if name == "random":
        return RandomPlans(rng)
    if name == "greedy":
        return GreedyPlans()
    raise ValueError(f"unknown policy {name!r} (random | greedy)")
