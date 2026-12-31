"""Value of a plan for the regret, the same in the abstract level and in the simulator.

It reads the true model: nothing here may be reachable from a learner.
"""

from __future__ import annotations

import numpy as np

from eosol.core.oracles import Oracle
from eosol.core.outcomes import OutcomeModel
from eosol.core.plan import Plan, RoundProblem


def true_means(outcomes: OutcomeModel, problem: RoundProblem) -> np.ndarray:
    """μ_p of every task of the round (A9), as if no target had been served."""
    return outcomes.mean_reward(problem.priority, problem.tasks.off_nadir_deg, problem.cell, problem.t)


def plan_mean_reward(mu: np.ndarray, problem: RoundProblem, plan: Plan, served: np.ndarray) -> float:
    """Σ μ_p of the planned tasks, with μ_p = 0 when the target is in D*_t (A21).

    Args:
        mu: Result of :func:`true_means`.
        problem: Problem of the round.
        plan: Feasible plan of ``problem``.
        served: D*_t as a mask over all the targets.
    """
    idx = np.array([problem.index[x] for x in plan.task_ids], dtype=int)
    return float(mu[idx][~served[problem.tasks.target[idx]]].sum())


def comparison_plan(mu: np.ndarray, problem: RoundProblem, oracle: Oracle, scores: np.ndarray | None = None, plan: Plan | None = None) -> Plan:
    """x*: the plan of ``oracle`` for the true μ_p on the problem that the learner saw.

    Args:
        mu: Result of :func:`true_means`.
        problem: Problem of the round.
        oracle: Oracle of x*.
        scores: Scores of the learner; give them, with ``plan``, only when ``oracle`` made that
            plan. If they are the true μ_p, x* is the plan itself: π* has regret 0 even when a
            time limit makes two solutions of the same problem differ.
        plan: Plan of the learner.
    """
    if plan is not None and scores is not None and np.array_equal(scores, mu):
        return plan
    return oracle.solve(mu, problem)
