"""Clairvoyant bound V*_H (A22): the best plan of the whole horizon, knowing every outcome.

It knows arrivals and outcomes in advance, so no online algorithm can exceed it. One path per
satellite spans all the rounds, budgets are per round and each target counts once. Only for
small instances: the model has every useful task of the horizon.
"""

from __future__ import annotations

from collections.abc import Set
from dataclasses import dataclass, fields

import numpy as np

from eosol.core.milp import solve_paths
from eosol.core.outcomes import OutcomeModel
from eosol.core.plan import Plan
from eosol.core.tasks import RoundTasks
from eosol.online.instance import Instance


@dataclass(frozen=True)
class Clairvoyant:
    value: float  # realized reward of the plans
    bound: float  # V*_H when ``optimal``, otherwise an upper bound on it
    optimal: bool
    plans: list[Plan]  # one per round


def clairvoyant(inst: Instance, outcomes: OutcomeModel, excluded: Set[int] = frozenset(), time_limit_s: float = 60.0) -> Clairvoyant:
    """Solve (A22).

    Args:
        inst: Instance.
        outcomes: True outcome model.
        excluded: Rounds in E. Their imposed plans are ignored, which can only raise the bound:
            in the real history they delay the first task of the next round and serve targets.
        time_limit_s: Limit of the solver, for the whole horizon.
    """
    tg, rounds, value = inst.targets, [], []
    for t, p in enumerate(inst.rounds, start=1):
        # (A4) without D_t: the constraint "each target once" takes its place
        p = p.take((tg.arrival_s[p.target] <= (t - 1) * inst.meta.period_s) & (t not in excluded))
        rho, rows = inst.priority_at(t)[p.target], zip(p.task_id.tolist(), tg.cell[p.target].tolist(), p.off_nadir_deg.tolist())
        real = [outcomes.realize(x, c, phi, t) for x, c, phi in rows]
        rounds.append(p)
        value.append(rho * np.array([o.success * o.quality for o in real], dtype=float))
    tasks = RoundTasks(*(np.concatenate([getattr(p, f.name) for p in rounds]) for f in fields(RoundTasks)))
    value, rnd = np.concatenate(value), np.repeat(np.arange(len(rounds)), [len(p) for p in rounds])
    n_sat = len(inst.satellites)
    res = solve_paths(value, tasks, rnd, inst.satellites, [None] * n_sat, inst.memory_budget, inst.energy_budget, time_limit_s)
    paths = res.paths if res.paths is not None else [[] for _ in range(n_sat)]
    plans = [Plan(tuple(tuple(tasks.task_id[n] for n in path if rnd[n] == r) for path in paths)) for r in range(len(rounds))]
    total = float(sum(value[n] for path in paths for n in path))
    return Clairvoyant(total, max(res.bound, total), res.optimal, plans)
