"""Problem of one round, joint plan and feasibility check: (9)-(13), (A3)-(A5).

The same problem, plan and validator serve the abstract level and the simulator.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from eosol.core.platform import SatelliteParams
from eosol.core.tasks import RoundTasks
from eosol.core.transitions import pointing_angle_deg, slew_time_s, transition_time_s

#: Absolute tolerance of every inequality (s, images, J). Oracles and validator share it.
TOL = 1e-6

#: Fictitious nodes s_jt and e_jt of the compatibility graph.
START, END = -1, -2


@dataclass(frozen=True)
class LastTask:
    """ℓ_j: last task executed by a satellite, possibly several rounds ago."""

    end_s: float  # t_ℓ + d_ℓ
    pointing: np.ndarray


@dataclass(frozen=True)
class Arcs:
    """Arcs of one satellite; nodes are task indices of the problem, or START and END."""

    tail: np.ndarray
    head: np.ndarray
    slew_s: np.ndarray  # ΔV that consumes energy: 0 on the arcs of START and END


@dataclass(frozen=True)
class RoundProblem:
    """What oracle and learner may see of round t: U_t, Θ_t and X_t(h_t).

    It has no reference to the instance, the seed, θ or the true state D*_t.
    """

    t: int
    n_classes: int  # K
    satellites: tuple[SatelliteParams, ...]
    memory_budget: np.ndarray  # M^C of the round, one per satellite
    energy_budget: np.ndarray  # E^C of the round, one per satellite
    last: tuple[LastTask | None, ...]  # ℓ_j
    tasks: RoundTasks  # Θ_t, after the filter (A4)
    cell: np.ndarray  # c(p)
    priority: np.ndarray  # ρ_p
    weight: np.ndarray | None = None  # w_p (A9); None when q and ν are hidden from the learner

    def __len__(self) -> int:
        return len(self.tasks)

    @cached_property
    def index(self) -> dict[str, int]:
        """Task id → position in the arrays."""
        return {p: n for n, p in enumerate(self.tasks.task_id.tolist())}

    def arcs(self, j: int) -> Arcs:
        """Arcs of satellite ``j``: (A3), start arcs (A5), arcs to the end and START → END.

        Computed on request: the greedy oracle does not need them.
        """
        p, sat = self.tasks, self.satellites[j]
        nodes = np.flatnonzero(p.sat == j)
        u, start = p.pointing[nodes], p.start_s[nodes]
        end = start + p.duration_s[nodes]
        slew = slew_time_s(pointing_angle_deg(u[:, None], u[None, :]), sat.slew)
        a, b = np.nonzero((start[:, None] < start[None, :]) & (end[:, None] + transition_time_s(slew, sat.slew) <= start[None, :] + TOL))
        first = nodes
        if self.last[j] is not None:
            reach = self.last[j].end_s + transition_time_s(slew_time_s(pointing_angle_deg(u, self.last[j].pointing), sat.slew), sat.slew)
            first = nodes[reach <= start + TOL]
        tail = np.concatenate([nodes[a], np.full(len(first), START), nodes, [START]])
        head = np.concatenate([nodes[b], first, np.full(len(nodes), END), [END]])
        return Arcs(tail.astype(int), head.astype(int), np.r_[slew[a, b], np.zeros(len(first) + len(nodes) + 1)])


@dataclass(frozen=True)
class Plan:
    """Joint plan x_t: for each satellite, in index order, the sequence of its task ids."""

    paths: tuple[tuple[str, ...], ...]

    @classmethod
    def empty(cls, n_satellites: int) -> Plan:
        return cls(((),) * n_satellites)

    @property
    def task_ids(self) -> tuple[str, ...]:
        """Every task of the plan, satellite by satellite."""
        return tuple(p for path in self.paths for p in path)


@dataclass(frozen=True)
class Violation:
    constraint: str  # "availability", "(10)", "(A3)", "(A5)", "(9)", "(12)" or "(13)"
    detail: str


class InfeasiblePlan(ValueError):
    """A plan outside X_t(h_t): always a bug, never corrected silently."""

    def __init__(self, violations: list[Violation]) -> None:
        super().__init__("; ".join(f"{v.constraint}: {v.detail}" for v in violations))
        self.violations = violations


def plan_consumption(problem: RoundProblem, j: int, path: list[int]) -> tuple[float, float]:
    """Memory [images] and energy [J] of a path of satellite ``j`` (task indices).

    As in the paper, the slew from ℓ_j to the first task is not charged.
    """
    if not path:
        return 0.0, 0.0
    p, sat = problem.tasks, problem.satellites[j]
    imaging = float(p.duration_s[path].sum())
    u = p.pointing[path]
    slew = float(slew_time_s(pointing_angle_deg(u[:-1], u[1:]), sat.slew).sum())
    return imaging * sat.memory_rate, imaging * sat.imaging_power_w + slew * sat.slew_power_w


def find_violations(problem: RoundProblem, plan: Plan) -> list[Violation]:
    """Every constraint broken by ``plan`` (empty list = feasible)."""
    if len(plan.paths) != len(problem.satellites):
        return [Violation("availability", f"{len(plan.paths)} paths for {len(problem.satellites)} satellites")]
    out: list[Violation] = []
    p, seen = problem.tasks, {}
    for j, ids in enumerate(plan.paths):
        sat = problem.satellites[j]
        for x in ids:
            if x not in problem.index:
                out.append(Violation("availability", f"{x} is not a task of round {problem.t}"))
            elif p.sat[problem.index[x]] != j:
                out.append(Violation("availability", f"{x} assigned to {sat.name}"))
        path = [problem.index[x] for x in ids if x in problem.index]
        for a, b in zip(path, path[1:]):
            if p.start_s[b] <= p.start_s[a]:
                out.append(Violation("(10)", f"{p.task_id[b]} does not start after {p.task_id[a]}"))
                continue
            dv = slew_time_s(pointing_angle_deg(p.pointing[a], p.pointing[b]), sat.slew)
            if p.start_s[a] + p.duration_s[a] + transition_time_s(dv, sat.slew) > p.start_s[b] + TOL:
                out.append(Violation("(A3)", f"{p.task_id[a]} → {p.task_id[b]}"))
        if path and problem.last[j] is not None:
            dv = slew_time_s(pointing_angle_deg(problem.last[j].pointing, p.pointing[path[0]]), sat.slew)
            if problem.last[j].end_s + transition_time_s(dv, sat.slew) > p.start_s[path[0]] + TOL:
                out.append(Violation("(A5)", f"last task of {sat.name} → {p.task_id[path[0]]}"))
        for a in path:
            i = int(p.target[a])
            if i in seen:
                out.append(Violation("(9)", f"{p.task_id[a]} and {seen[i]} observe the same target"))
            seen.setdefault(i, p.task_id[a])
        memory, energy = plan_consumption(problem, j, path)
        if memory > problem.memory_budget[j] + TOL:
            out.append(Violation("(12)", f"{sat.name} uses {memory:g} of {problem.memory_budget[j]:g} images"))
        if energy > problem.energy_budget[j] + TOL:
            out.append(Violation("(13)", f"{sat.name} uses {energy:g} of {problem.energy_budget[j]:g} J"))
    return out


def validate_plan(problem: RoundProblem, plan: Plan) -> None:
    """Raise :class:`InfeasiblePlan` with every violation, if any."""
    violations = find_violations(problem, plan)
    if violations:
        raise InfeasiblePlan(violations)
