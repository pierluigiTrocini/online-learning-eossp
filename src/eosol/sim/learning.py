"""Rows of the log about learning: what the learner believes and why it chose its tasks.

What is not defined is ``None``, never NaN: a browser cannot read NaN in JSON.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from eosol.core.learners import Inspection, known_weight
from eosol.policies.plans import LearnerPolicy


def number(x: float) -> float | None:
    """Value written to the log: six decimals, ``None`` when it is not defined."""
    x = float(x)
    return round(x, 6) if math.isfinite(x) else None


def _inspect(policy: LearnerPolicy, t: int) -> Inspection | None:
    return policy.learner.inspect(t) if hasattr(policy.learner, "inspect") else None


def cell_rows(policy: LearnerPolicy, t: int, theta: np.ndarray) -> list[dict[str, Any]]:
    """Table ``learner_cells``: one row per class, empty for a learner without estimates.

    Call it after the decision of round ``t``. ``theta`` is the true θ_t, put next to the estimate
    for the viewer: it does not come from the learner and never goes to it.
    """
    x = _inspect(policy, t)
    if x is None:
        return []
    return [
        dict(t=t, cell_id=c, n=int(x.n[c]), s=int(x.s[c]), estimate=number(x.estimate[c]), bonus=number(x.bonus[c]), index=number(x.index[c]), low=number(x.low[c]), high=number(x.high[c]), theta=number(theta[c]))
        for c in range(len(x.n))
    ]


def choice_rows(policy: LearnerPolicy) -> list[dict[str, Any]]:
    """Table ``choices``: the tasks of the last plan, in the order of the satellites.

    For a learner with estimates score = weight × (estimate + bonus). A task is an exploration
    when the same oracle leaves it out of the plan made without the bonus. A class never observed
    has no estimate: without the bonus nothing supports it, so it counts as 0.
    """
    problem, scores, plan = policy.last.problem, policy.last.scores, policy.last.solution.plan
    x, weight = _inspect(policy, problem.t), known_weight(problem)
    without = None if x is None else set(policy.oracle.solve(weight * np.nan_to_num(x.estimate)[problem.cell], problem).task_ids)
    out = []
    for task_id in plan.task_ids:
        n = problem.index[task_id]
        c = int(problem.cell[n])
        out.append(dict(
            t=problem.t, task_id=str(task_id), cell_id=c, weight=number(weight[n]),
            estimate=None if x is None else number(x.estimate[c]), bonus=None if x is None else number(x.bonus[c]),
            score=number(scores[n]), exploration=None if without is None else task_id not in without,
        ))
    return out
