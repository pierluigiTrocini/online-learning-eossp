"""Combinatorial oracles O_t: from the scores of the tasks to a feasible joint plan (A25).

Every learner of an experiment uses the same oracle, so that the regret measures learning and
not the solver.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from eosol.core.plan import END, START, TOL, Plan, RoundProblem, find_violations
from eosol.core.transitions import pointing_angle_deg, slew_time_s, transition_time_s


class Oracle(Protocol):
    name: str

    def solve(self, scores: np.ndarray, problem: RoundProblem) -> Plan: ...


def check_scores(scores: np.ndarray, problem: RoundProblem) -> np.ndarray:
    """Scores as a float vector, one per task; NaN or a wrong length is an error."""
    s = np.asarray(scores, dtype=float)
    if s.shape != (len(problem),):
        raise ValueError(f"scores have shape {s.shape}, expected ({len(problem)},)")
    if np.isnan(s).any():
        raise ValueError("scores contain NaN")
    return s


def plan_value(scores: np.ndarray, problem: RoundProblem, plan: Plan) -> float:
    """Sum of the scores of the tasks of ``plan``."""
    return float(sum(scores[problem.index[x]] for x in plan.task_ids))


class GreedyOracle:
    """Insertion by decreasing score (ties by task id); scores ≤ 0 are ignored.

    A task enters at its place in time if (9), (A3) or (A5), (12) and (13) still hold. No swap
    and no local search. No approximation ratio is known.
    """

    name = "greedy"

    def solve(self, scores: np.ndarray, problem: RoundProblem) -> Plan:
        s, p = check_scores(scores, problem), problem.tasks
        n_sat = len(problem.satellites)
        order = np.lexsort((p.task_id.astype(str), -s)) if len(p) else np.empty(0, dtype=int)
        paths: list[list[int]] = [[] for _ in range(n_sat)]
        slews: list[list[float]] = [[] for _ in range(n_sat)]  # ΔV of the consecutive pairs of a path
        imaging, used = [0.0] * n_sat, set()
        shortest = [float(p.duration_s[p.sat == j].min(initial=np.inf)) for j in range(n_sat)]
        has_room = [self._memory_left(problem, j, 0.0) >= shortest[j] * problem.satellites[j].memory_rate for j in range(n_sat)]
        sat, target, start, dur = p.sat.tolist(), p.target.tolist(), p.start_s.tolist(), p.duration_s.tolist()
        for n in order.tolist():
            if s[n] <= 0 or not any(has_room):
                break
            j = sat[n]
            if not has_room[j] or target[n] in used:
                continue
            path, params = paths[j], problem.satellites[j]
            if dur[n] * params.memory_rate > self._memory_left(problem, j, imaging[j]):
                continue
            k = sum(start[m] < start[n] for m in path)
            before = after = None  # ΔV of the two new slews
            if k > 0 or problem.last[j] is not None:
                u, end = (p.pointing[path[k - 1]], start[path[k - 1]] + dur[path[k - 1]]) if k > 0 else (problem.last[j].pointing, problem.last[j].end_s)
                dv = float(slew_time_s(pointing_angle_deg(u, p.pointing[n]), params.slew))
                if end + transition_time_s(dv, params.slew) > start[n] + TOL:
                    continue
                before = dv if k > 0 else None  # the slew from ℓ_j consumes no budget
            if k < len(path):
                dv = float(slew_time_s(pointing_angle_deg(p.pointing[n], p.pointing[path[k]]), params.slew))
                if start[n] + dur[n] + transition_time_s(dv, params.slew) > start[path[k]] + TOL:
                    continue
                after = dv
            new = [x for x in (before, after) if x is not None]
            old = [k - 1] if before is not None and after is not None else []  # replaced slew
            slew = sum(slews[j]) - sum(slews[j][x] for x in old) + sum(new)
            if (imaging[j] + dur[n]) * params.imaging_power_w + slew * params.slew_power_w > problem.energy_budget[j] + TOL:
                continue
            lo = k - 1 if before is not None else k
            slews[j][lo : lo + len(old)] = new
            path.insert(k, n)
            imaging[j] += dur[n]
            used.add(target[n])
            has_room[j] = self._memory_left(problem, j, imaging[j]) >= shortest[j] * params.memory_rate
        return Plan(tuple(tuple(p.task_id[n] for n in path) for path in paths))

    @staticmethod
    def _memory_left(problem: RoundProblem, j: int, imaging_s: float) -> float:
        return problem.memory_budget[j] - imaging_s * problem.satellites[j].memory_rate + TOL


class EnumerationOracle:
    """Exact optimum by complete enumeration. For tests, on tiny problems only."""

    name = "enumeration"

    def __init__(self, max_tasks: int = 14) -> None:
        self.max_tasks = max_tasks

    def solve(self, scores: np.ndarray, problem: RoundProblem) -> Plan:
        s, p = check_scores(scores, problem), problem.tasks
        if len(p) > self.max_tasks:
            raise ValueError(f"{len(p)} tasks: enumeration is limited to {self.max_tasks}")
        n_sat, options = len(problem.satellites), []
        for j in range(n_sat):
            nodes = [n for n in np.argsort(p.start_s, kind="stable") if p.sat[n] == j]
            feasible = []
            for mask in range(2 ** len(nodes)):
                ids = tuple(p.task_id[n] for b, n in enumerate(nodes) if mask >> b & 1)
                plan = Plan(tuple(ids if i == j else () for i in range(n_sat)))
                if not find_violations(problem, plan):
                    idx = [problem.index[x] for x in ids]
                    feasible.append((float(s[idx].sum()), frozenset(p.target[idx].tolist()), ids))
            options.append(sorted(feasible, key=lambda x: (-x[0], x[2])))
        best: tuple[float, tuple] = (-np.inf, ())

        def extend(j: int, value: float, targets: frozenset, paths: tuple) -> None:
            nonlocal best
            if j == n_sat:
                if value > best[0]:
                    best = (value, paths)
                return
            for v, tg, ids in options[j]:
                if value + v + sum(o[0][0] for o in options[j + 1 :]) <= best[0]:
                    break
                if targets.isdisjoint(tg):
                    extend(j + 1, value + v, targets | tg, (*paths, ids))

        extend(0, 0.0, frozenset(), ())
        return Plan(best[1])


def dp_upper_bound(scores: np.ndarray, problem: RoundProblem) -> tuple[float, list[list[str]]]:
    """Upper bound of a round: the best path of each satellite on its DAG (A3), (A5), (10).

    It ignores what couples tasks and satellites, that is (9), (12) and (13), so the paths may
    not form a feasible plan. Dynamic programming, linear in the number of arcs.

    Returns:
        The sum of the values, and the task ids of the path of every satellite.
    """
    s, p = check_scores(scores, problem), problem.tasks
    total, paths = 0.0, []
    for j in range(len(problem.satellites)):
        a = problem.arcs(j)
        inner = np.flatnonzero((a.tail >= 0) & (a.head >= 0))
        inner = inner[np.lexsort((a.tail[inner], a.head[inner]))]
        tails, heads = a.tail[inner], a.head[inner]
        best = np.full(len(p), -np.inf)  # largest value of a path that ends in the task
        previous = np.full(len(p), START)
        reachable = a.head[(a.tail == START) & (a.head != END)]
        best[reachable] = s[reachable]
        nodes = np.flatnonzero(p.sat == j)
        for n in nodes[np.argsort(p.start_s[nodes], kind="stable")].tolist():
            before = tails[np.searchsorted(heads, n) : np.searchsorted(heads, n, side="right")]
            if len(before):
                m = int(before[np.argmax(best[before])])
                if best[m] + s[n] > best[n]:
                    best[n], previous[n] = best[m] + s[n], m
        path, at = [], int(nodes[np.argmax(best[nodes])]) if len(nodes) else START
        if at != START and best[at] > 0:
            total += float(best[at])
            while at != START:
                path.append(p.task_id[at])
                at = int(previous[at])
        paths.append(path[::-1])
    return total, paths
