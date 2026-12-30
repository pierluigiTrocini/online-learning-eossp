"""Exact oracle: the integer model (8)-(13) solved by HiGHS (through SciPy).

One binary per arc of the compatibility graph (A3). It serves to measure the gap of the greedy
oracle on a sample of rounds and, over a whole horizon, to compute the clairvoyant bound (A22).

Most arcs join tasks far apart in time, always compatible. When their slew cannot matter for
(13), a chain of waiting nodes replaces them: same plans, far fewer arcs.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array

from eosol.config.models import OracleSpec
from eosol.core.oracles import GreedyOracle, Oracle, Solution, check_scores, plan_value, quick_upper_bound
from eosol.core.plan import TOL, LastTask, Plan, RoundProblem
from eosol.core.platform import SatelliteParams
from eosol.core.tasks import RoundTasks
from eosol.core.transitions import pointing_angle_deg, slew_time_s, transition_time_s


@dataclass(frozen=True)
class PathSolution:
    """Solution of :func:`solve_paths`."""

    paths: list[list[int]] | None  # task indices per satellite; None when no plan was found
    bound: float  # proven upper bound on the optimum
    optimal: bool  # the solver closed the gap within its tolerance


class _Graph:
    """Nodes and arcs of all satellites.

    Nodes: tasks, then waiting nodes, then e_j and s_j. A waiting node stands for "free to
    start any task from this time on".
    """

    def __init__(self, p: RoundTasks, rnd: np.ndarray, sats: Sequence[SatelliteParams], last: Sequence[LastTask | None], memory: np.ndarray, energy: np.ndarray) -> None:
        self._cols: list[tuple[np.ndarray, ...]] = []
        n_sat, end = len(sats), p.start_s + p.duration_s
        self.first_wait = nxt = len(p)
        ends = []  # arcs of s_j and e_j, whose node numbers are known only after the loop
        for j, sat in enumerate(sats):
            mine = np.flatnonzero(p.sat == j)
            mine = mine[np.argsort(p.start_s[mine], kind="stable")]
            first = mine
            if last[j] is not None and len(mine):
                slew = slew_time_s(pointing_angle_deg(p.pointing[mine], last[j].pointing), sat.slew)
                first = mine[last[j].end_s + transition_time_s(slew, sat.slew) <= p.start_s[mine] + TOL]  # (A5)
            ends.append((first, mine))
            if not len(mine):
                continue
            worst = float(slew_time_s(180.0, sat.slew))
            far = float(transition_time_s(worst, sat.slew))  # after this time every task is compatible
            times = np.unique(p.start_s[mine])
            wait = nxt + np.arange(len(times))
            nxt += len(times)
            self._add(j, wait[:-1], wait[1:])
            self._add(j, wait[np.searchsorted(times, p.start_s[mine])], mine, task=mine)
            for r in np.unique(rnd[mine]):
                a = mine[rnd[mine] == r]
                # (13) cannot bind with as many images as (12) allows and every slew of 180°
                images = np.floor(memory[j, r] / (p.duration_s[a].min() * sat.memory_rate) + TOL)
                loose = memory[j, r] / sat.memory_rate * sat.imaging_power_w + images * worst * sat.slew_power_w <= energy[j, r]
                b = mine[(p.start_s[mine] > p.start_s[a].min()) & ((rnd[mine] == r) | (p.start_s[mine] < end[a].max() + far))]
                slew = slew_time_s(pointing_angle_deg(p.pointing[a][:, None], p.pointing[b][None, :]), sat.slew)
                ok = (p.start_s[a][:, None] < p.start_s[b]) & (end[a][:, None] + transition_time_s(slew, sat.slew) <= p.start_s[b] + TOL)
                same = rnd[b] == r
                near = p.start_s[b] < end[a][:, None] + far
                x, y = np.nonzero(ok & (near if loose else near | same))
                # the slew towards the first task of a round is not charged, as in the paper
                self._add(j, a[x], b[y], np.where(same[y], slew[x, y], 0.0), b[y])
                k = np.searchsorted(times, end[a] + far - TOL)
                if not loose:
                    k = np.maximum(k, np.searchsorted(times, p.start_s[a].max(), side="right"))
                ok = k < len(times)
                self._add(j, a[ok], wait[k[ok]])
        self.first_end = nxt
        self.end, self.start = nxt + np.arange(n_sat), nxt + n_sat + np.arange(n_sat)
        self.n_nodes = nxt + 2 * n_sat
        for j, (first, mine) in enumerate(ends):
            self._add(j, np.full(len(first), self.start[j]), first, task=first)
            self._add(j, mine, np.full(len(mine), self.end[j]))
            self._add(j, self.start[j : j + 1], self.end[j : j + 1])

    def _add(self, j: int, tail: np.ndarray, head: np.ndarray, slew: np.ndarray | None = None, task: np.ndarray | None = None) -> None:
        n = len(tail)
        self._cols.append((tail, head, np.zeros(n) if slew is None else slew, np.full(n, j), np.full(n, -1) if task is None else task))

    def arrays(self) -> list[np.ndarray]:
        """Tail, head, ΔV charged, satellite and task entered (or -1) of every arc."""
        return [np.concatenate(x) for x in zip(*self._cols)]


def solve_paths(
    value: np.ndarray, p: RoundTasks, rnd: np.ndarray, sats: Sequence[SatelliteParams], last: Sequence[LastTask | None],
    memory: np.ndarray, energy: np.ndarray, time_limit_s: float, gap: float = 1e-6,
) -> PathSolution:
    """One path per satellite of largest total value, each target at most once.

    Args:
        value: Value of every task. Tasks with value ≤ 0 are left out: skipping a task keeps a
            path feasible and never costs more, because ΔV is a concave function of the angle.
        p: Tasks, of one round or of a whole horizon.
        rnd: Round of every task, 0-based: column of the budgets.
        sats: Satellites.
        last: ℓ_j before the first round.
        memory: M^C, shape (J, rounds).
        energy: E^C, shape (J, rounds).
        time_limit_s: Limit of the solver.
        gap: Relative gap at which the solver stops.
    """
    kept = np.flatnonzero(value > 0)
    if not len(kept):
        return PathSolution([[] for _ in sats], 0.0, True)
    p, s, rnd, n_sat, n_rounds = p.take(kept), value[kept], rnd[kept], len(sats), memory.shape[1]
    g = _Graph(p, rnd, sats, last, memory, energy)
    tail, head, slew, sat, task = g.arrays()
    n, into = len(tail), task >= 0
    arcs = np.arange(n)
    # (10): what enters a node leaves it; one unit leaves s_j and reaches e_j
    flow = coo_array((np.r_[np.ones(n), -np.ones(n)], (np.r_[head, tail], np.r_[arcs, arcs])), shape=(g.n_nodes, n)).tocsr()
    rhs = np.zeros(g.n_nodes)
    rhs[g.start], rhs[g.end] = -1.0, 1.0
    # (9): a target at most once, over all satellites and rounds
    targets, row = np.unique(p.target[task[into]], return_inverse=True)
    once = coo_array((np.ones(into.sum()), (row, arcs[into])), shape=(len(targets), n)).tocsr()
    # (12) and (13), one row per satellite and round, divided by the budget
    rate, e_i, e_m = (np.array([getattr(x, f) for x in sats])[sat[into]] for f in ("memory_rate", "imaging_power_w", "slew_power_w"))
    scale_m, scale_e = np.maximum(memory, 1e-9).ravel(), np.maximum(energy, 1e-9).ravel()
    row, dur = sat[into] * n_rounds + rnd[task[into]], p.duration_s[task[into]]
    shape = (n_sat * n_rounds, n)
    use_m = coo_array((dur * rate / scale_m[row], (row, arcs[into])), shape=shape).tocsr()
    use_e = coo_array(((dur * e_i + slew[into] * e_m) / scale_e[row], (row, arcs[into])), shape=shape).tocsr()
    res = milp(
        c=-np.where(into, s[task], 0.0), bounds=Bounds(0, 1),
        integrality=(tail < g.first_wait) | (head < g.first_wait) | (head >= g.first_end),  # the flow on the chain follows
        constraints=[
            LinearConstraint(flow, rhs, rhs), LinearConstraint(once, -np.inf, 1.0),
            LinearConstraint(use_m, -np.inf, memory.ravel() / scale_m), LinearConstraint(use_e, -np.inf, energy.ravel() / scale_e),
        ],
        options=dict(time_limit=time_limit_s, mip_rel_gap=gap),
    )
    optimal = res.status == 0
    if not optimal and res.status != 1:  # 1 = time limit; the empty plan is always feasible
        raise RuntimeError(f"HiGHS failed: {res.message}")
    trivial = float(sum(s[p.target == i].max() for i in np.unique(p.target)))
    dual = res.mip_dual_bound
    bound = min(trivial, -dual) if dual is not None and np.isfinite(dual) else trivial
    if res.x is None:
        return PathSolution(None, bound, False)
    step = {int(tail[k]): (int(head[k]), int(task[k])) for k in np.flatnonzero(res.x > 0.5)}
    paths = []
    for j in range(n_sat):
        path, at = [], int(g.start[j])
        while at != g.end[j]:
            at, entered = step[at]
            if entered >= 0:
                path.append(int(kept[entered]))
        paths.append(path)
    return PathSolution(paths, bound, optimal)


class MilpOracle:
    """Optimal joint plan of a round.

    Args:
        time_limit_s: Limit per round. When it expires, the best plan between the solver's and
            the greedy one is returned, and the round is counted in ``n_unproven``.
        gap: Relative gap at which the solver stops.
    """

    name = "milp"

    def __init__(self, time_limit_s: float = 60.0, gap: float = 1e-6) -> None:
        self.time_limit_s, self.gap = time_limit_s, gap
        self.n_solved = self.n_unproven = 0

    def solve(self, scores: np.ndarray, problem: RoundProblem) -> Plan:
        return self.solve_full(scores, problem).plan

    def solve_full(self, scores: np.ndarray, problem: RoundProblem) -> Solution:
        """Plan with its value and the proven bound: the smaller of the solver's and the quick one,
        which is much tighter when the time limit expires early."""
        s, p = check_scores(scores, problem), problem.tasks
        res = solve_paths(
            s, p, np.zeros(len(p), dtype=int), problem.satellites, problem.last,
            problem.memory_budget[:, None], problem.energy_budget[:, None], self.time_limit_s, self.gap,
        )
        plans = [Plan(tuple(tuple(p.task_id[n] for n in path) for path in res.paths))] if res.paths is not None else []
        if not res.optimal:
            plans.append(GreedyOracle().solve(s, problem))
        plan = max(plans, key=lambda x: plan_value(s, problem, x))
        value = plan_value(s, problem, plan)
        bound = res.bound if res.optimal else min(res.bound, quick_upper_bound(s, problem))
        optimal = res.optimal or value >= bound  # also proven when the plan reaches the quick bound
        self.n_solved += 1
        self.n_unproven += not optimal
        return Solution(plan, value, max(bound, value), optimal)


def make_oracle(spec: OracleSpec) -> Oracle:
    """Oracle described by ``spec``."""
    return MilpOracle(spec.time_limit_s) if spec.kind == "milp" else GreedyOracle()
