"""Policies that return a joint plan (``features.joint_plan``): a learner and an oracle.

The learners are those of :mod:`eosol.core.learners`, the same objects of the abstract level:
nothing about learning is written here. ``greedy`` and ``random`` are the demonstration policies
of the first episodes, now expressed as learners that learn nothing.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from pydantic import TypeAdapter

from eosol.config.models import GreedySpec, LearnerSpec, OracleSpec, ScenarioConfig, check_window
from eosol.core.learners import KnownTheta, Learner, PriorityQuality, RandomScores, make_learner
from eosol.core.milp import make_oracle
from eosol.core.oracles import Oracle, Solution
from eosol.core.outcomes import Feedback, OutcomeModel
from eosol.core.plan import Plan, RoundProblem
from eosol.seeding import SeedManager

DEMOS = ("greedy", "random")
REFERENCE = "known_theta"  # π*
#: A demonstration policy or π* by name, or the description of a learner.
PolicySpec = str | LearnerSpec


class PlanPolicy(Protocol):
    name: str

    def plan(self, problem: RoundProblem) -> Plan: ...

    def update(self, feedback: Sequence[Feedback]) -> None: ...


@dataclass(frozen=True)
class Decision:
    """What the learner decided in a round, kept for the log and the regret."""

    problem: RoundProblem
    scores: np.ndarray
    solution: Solution


class LearnerPolicy:
    """Scores of ``learner``, plan of ``oracle`` (A25).

    It holds nothing about the true model, unless the learner is π*.
    """

    def __init__(self, learner: Learner, oracle: Oracle, name: str | None = None) -> None:
        self.learner, self.oracle, self.name = learner, oracle, name or learner.name
        self.last: Decision | None = None

    def plan(self, problem: RoundProblem) -> Plan:
        scores = self.learner.select(problem)
        self.last = Decision(problem, scores, self.oracle.solve_full(scores, problem))
        return self.last.solution.plan

    def update(self, feedback: Sequence[Feedback]) -> None:
        self.learner.update(feedback)


def parse_policy(value: Any) -> PolicySpec:
    """Policy from a name or from the description of a learner (a dict, as in the YAML files)."""
    if isinstance(value, str):
        if value not in (*DEMOS, REFERENCE):
            raise ValueError(f"unknown policy {value!r} ({' | '.join((*DEMOS, REFERENCE))}, or the description of a learner)")
        return value
    return TypeAdapter(LearnerSpec).validate_python(value)


def policy_label(policy: PolicySpec) -> str:
    return policy if isinstance(policy, str) else policy.label


def check_policy(policy: PolicySpec, cfg: ScenarioConfig) -> None:
    """Raise ValueError when ``cfg`` cannot run ``policy``."""
    if policy in DEMOS:
        return
    if not (cfg.features.joint_plan and cfg.features.ground_reward):
        raise ValueError(f"policy {policy_label(policy)!r} needs features.joint_plan and features.ground_reward in the scenario: it decides whole plans and learns from the feedback")
    if not isinstance(policy, str):
        check_window(policy, cfg.ground.max_delay_rounds)


def make_plan_policy(policy: PolicySpec, cfg: ScenarioConfig, seeds: SeedManager, true_model: OutcomeModel | None = None, oracle: OracleSpec = GreedySpec()) -> LearnerPolicy:
    """Policy described by ``policy``. Only π* receives ``true_model``."""
    if policy == "greedy":
        learner: Learner = PriorityQuality()
    elif policy == "random":
        learner = RandomScores(seeds.generator("policy"))
    elif policy == REFERENCE:
        if true_model is None:
            raise ValueError("π* needs the true outcome model")
        learner = KnownTheta(true_model)
    elif isinstance(policy, str):
        raise ValueError(f"unknown policy {policy!r}")
    else:
        learner = make_learner(policy, cfg.outcomes, cfg.cells.n_classes, seeds)
    return LearnerPolicy(learner, make_oracle(oracle), policy_label(policy))
