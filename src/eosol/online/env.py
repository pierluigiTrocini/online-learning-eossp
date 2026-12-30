"""Online environment of the abstract level: the protocol of §6 of the formulation.

    for t in 1..H:
        learner.update(env.deliver(t))      # F_t (A15); D_t updated (A16)
        problem = env.problem(t)            # U_t, Θ_t, X_t(h_t)
        plan = oracle.solve(learner.select(problem), problem)
        env.execute(plan)                   # validate, realize Z and Q, queue the feedback

A target is available in round t if it has arrived, is not in D_t and is not in V_t, the targets
with a task executed in a round s < t whose feedback has not arrived yet (s + δ + 1 > t):

    U_t = { i : a_i ≤ (t − 1)Π,  i ∉ D_t,  i ∉ V_t }

The learner only receives the round problem and the feedback. θ, D*_t and the outcomes not
delivered yet are private attributes.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from eosol.core.outcomes import OBSERVED, Feedback, OutcomeModel
from eosol.core.plan import LastTask, Plan, RoundProblem, plan_consumption, validate_plan
from eosol.online.instance import Instance
from eosol.seeding import SeedManager


class TaskDelay:
    """δ_p of (A15): uniform in 0..δ_max, a function of seed and task id only (exogenous, H9)."""

    def __init__(self, seeds: SeedManager, max_delay: int) -> None:
        self._seeds, self.max_delay = seeds, max_delay

    def __call__(self, task_id: str) -> int:
        return int(self._seeds.uniform_for("delays", task_id) * (self.max_delay + 1)) if self.max_delay else 0


@dataclass(frozen=True)
class RoundResult:
    """Quantities of one round, for the regret. Not visible to the learner."""

    t: int
    controlled: bool  # False: the round does not enter the regret
    reward: float  # Σ r_p (A8)
    mean_reward: float  # Σ μ_p, with μ_p = 0 when the target is in D*_t (A21)
    n_visible: int  # distinct targets in Θ_t
    n_tasks: int
    n_successes: int  # first successes
    n_duplicates: int  # tasks on a target already in D*_t
    memory_use: float  # largest share of M^C used by a satellite
    energy_use: float  # largest share of E^C used by a satellite
    per_round_regret: float | None = None  # Σ μ_p of x* minus Σ μ_p of the plan; filled by the runner
    certified_ratio: float | None = None  # value of the plan over a proven bound, with the scores of the learner; filled by the runner


def _share(used: float, budget: float) -> float:
    return used / budget if budget > 0 else 0.0


class OnlineEnv:
    """One episode of one learner on an instance.

    Args:
        instance: Validated instance.
        outcomes: True outcome model.
        delay: δ_p in rounds, a function of the task id only. Default: 0, the feedback of round
            s arrives at the start of round s + 1.
        allow_in_flight: Keep the targets of V_t available. A repeated success is worth 0.
    """

    def __init__(self, instance: Instance, outcomes: OutcomeModel, delay: Callable[[str], int] | None = None, allow_in_flight: bool = False) -> None:
        self._inst, self._outcomes = instance, outcomes
        self._delay = delay or (lambda task_id: 0)
        self._queue: dict[int, list[tuple[Feedback, int, int]]] = defaultdict(list)  # arrival round → (feedback, target, S)
        self._known = np.zeros(len(instance.targets), dtype=bool)  # D_t
        self._served = np.zeros(len(instance.targets), dtype=bool)  # D*_t
        self._allow_in_flight = allow_in_flight
        self._in_flight = np.zeros(len(instance.targets), dtype=int)  # V_t: outcomes in flight per target
        self._last: list[LastTask | None] = [None] * len(instance.satellites)
        self._delivered = 0  # last round whose feedback has been delivered
        self._executed = 0  # last round executed
        self._problem: RoundProblem | None = None

    def deliver(self, t: int) -> list[Feedback]:
        """F_t: feedback arrived before round ``t``. Call once per round, first.

        Every success enters D_t and every outcome frees its target from V_t, those of the
        emergency channel included; the learner only gets the feedback of the rounds it controls.
        """
        if t != self._delivered + 1 or self._executed != self._delivered or t > self._inst.meta.n_rounds:
            raise RuntimeError(f"deliver({t}) out of order")
        self._delivered = t
        arrived = self._queue.pop(t, [])
        for _, target, success in arrived:
            self._known[target] |= bool(success)
            self._in_flight[target] -= 1
        return [f for f, _, _ in arrived if f.controlled]

    def problem(self, t: int) -> RoundProblem:
        """Problem of round ``t``: tasks of the requests in U_t (A4), budgets and ℓ_j."""
        if t != self._delivered or t == self._executed:
            raise RuntimeError(f"problem({t}) out of order")
        if self._problem is None:
            inst, tg = self._inst, self._inst.targets
            tasks = inst.rounds[t - 1]
            closed = self._known if self._allow_in_flight else self._known | (self._in_flight > 0)
            tasks = tasks.take((tg.arrival_s[tasks.target] <= (t - 1) * inst.meta.period_s) & ~closed[tasks.target])
            priority, quality = inst.priority_at(t)[tasks.target], self._outcomes.quality
            self._problem = RoundProblem(
                t=t, n_classes=inst.meta.n_classes, satellites=inst.satellites,
                memory_budget=inst.memory_budget[:, t - 1].copy(), energy_budget=inst.energy_budget[:, t - 1].copy(),
                last=tuple(self._last), tasks=tasks, cell=tg.cell[tasks.target], priority=priority,
                weight=quality.weight(priority, tasks.off_nadir_deg) if quality.cfg.quality_known else None,
            )
        return self._problem

    def mean_reward(self, plan: Plan) -> float:
        """Σ μ_p of ``plan`` on the current problem, with μ_p = 0 when the target is in D*_t (A21).

        For the regret only: it reads θ and the outcomes not delivered yet.
        """
        prob = self._problem
        if prob is None:
            raise RuntimeError("mean_reward() before problem()")
        p, idx = prob.tasks, np.array([prob.index[x] for x in plan.task_ids], dtype=int)
        mu = self._outcomes.mean_reward(prob.priority[idx], p.off_nadir_deg[idx], prob.cell[idx], prob.t)
        return float(mu[~self._served[p.target[idx]]].sum())

    def execute(self, plan: Plan, controlled: bool = True) -> RoundResult:
        """Execute the joint plan of the current round; an infeasible plan is an error."""
        prob = self._problem
        if prob is None:
            raise RuntimeError("execute() before problem()")
        validate_plan(prob, plan)
        p, t = prob.tasks, prob.t
        idx = np.array([prob.index[x] for x in plan.task_ids], dtype=int)
        mean_reward = self.mean_reward(plan)
        repeated = self._served[p.target[idx]]
        reward, new = 0.0, []
        for n, dup in zip(idx.tolist(), repeated.tolist()):
            task_id, target, cell = p.task_id[n], int(p.target[n]), int(prob.cell[n])
            o = self._outcomes.realize(task_id, cell, float(p.off_nadir_deg[n]), t)
            if o.success and not dup:
                reward += float(prob.priority[n]) * o.quality
                new.append(target)
            f = Feedback(task_id, t, cell, OBSERVED, o.clear_sky, o.clear_sky * o.quality, controlled)
            self._queue[t + self._delay(task_id) + 1].append((f, target, o.success))
            self._in_flight[target] += 1
        self._served[new] = True  # after the loop: D*_t is the state before the round
        use = []
        for j, ids in enumerate(plan.paths):
            path = [prob.index[x] for x in ids]
            memory, energy = plan_consumption(prob, j, path)
            use.append((_share(memory, prob.memory_budget[j]), _share(energy, prob.energy_budget[j])))
            if path:
                self._last[j] = LastTask(float(p.start_s[path[-1]] + p.duration_s[path[-1]]), p.pointing[path[-1]])
        self._problem, self._executed = None, t
        return RoundResult(
            t=t, controlled=controlled, reward=reward, mean_reward=mean_reward,
            n_visible=len(np.unique(p.target)), n_tasks=len(idx), n_successes=len(new), n_duplicates=int(repeated.sum()),
            memory_use=float(max(u[0] for u in use)), energy_use=float(max(u[1] for u in use)),
        )
