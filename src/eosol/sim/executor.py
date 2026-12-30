"""R3: execution of a joint plan by the satellites of BSK-RL.

Every satellite is commanded on its own: who finishes a task gets the next one, the others go
on. For a task p the satellite

1. gets the image command early enough for the longest possible slew;
2. takes the image at t_p (within the tolerance of the instrument);
3. keeps pointing until t_p + d_p, as the abstract model assumes; only then it moves on.

In the free time it downlinks if it has images and a station is in view, otherwise it charges;
downlink never takes the place of a planned task. A task without an image is a physical
divergence: it is logged as ``not_executed`` and the plan goes on.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

from eosol.config.models import Satellite as SatelliteConfig
from eosol.core.plan import Plan, RoundProblem, plan_consumption
from eosol.core.transitions import slew_time_s, transition_time_s
from eosol.policies.demo import ground_station_visible
from eosol.sim.satellites import ACTION_CHARGE, ACTION_DOWNLINK

EXECUTED, NOT_EXECUTED = "executed", "not_executed"


@dataclass
class PlannedTask:
    """A task of the plan and what became of it."""

    task_id: str
    t: int
    sat: str
    target_id: str
    cell_id: int
    order: int  # position in the path of the satellite, from 0
    start_s: float  # t_p
    end_s: float  # t_p + d_p
    off_nadir_deg: float  # φ_p of the catalogue
    priority: float  # ρ_p known when the plan was made
    memory: float  # share of (12) [images]
    energy_j: float  # share of (13), slew from the previous task included
    controlled: bool = True
    t_image: float | None = None  # None until the image is taken
    reason: str | None = None  # why it was not executed

    def row(self) -> dict:
        """Row of the ``plans`` table: planned against executed."""
        return dict(
            t=self.t, sat=self.sat, order=self.order, task_id=self.task_id, target_id=self.target_id,
            start_s=self.start_s, memory=round(self.memory, 6), energy_j=round(self.energy_j, 3),
            status=EXECUTED if self.t_image is not None else NOT_EXECUTED,
            t_image=None if self.t_image is None else round(self.t_image, 3), reason=self.reason,
        )


@dataclass
class _Queue:
    todo: deque[PlannedTask] = field(default_factory=deque)
    current: PlannedTask | None = None


class PlanExecutor:
    """Policy of the inner loop that follows the joint plans.

    Args:
        cfg: Platform parameters (A2).
        targets: BSK-RL target objects by target id.
        on_done: Called with every planned task once its fate is known, in time order.
    """

    name = "plan"

    def __init__(self, cfg: SatelliteConfig, targets: dict, on_done: Callable[[PlannedTask], None]) -> None:
        self._targets, self._on_done = targets, on_done
        #: [s] how early the image command is sent: the longest slew of (A2), 180°
        self.lead_s = float(transition_time_s(slew_time_s(180.0, cfg.slew), cfg.slew))
        self._queues: dict[str, _Queue] = {}
        self._t1 = 0.0  # end of the current round

    def load(self, problem: RoundProblem, plan: Plan, target_ids: list[str], t1: float, controlled: bool = True) -> list[PlannedTask]:
        """Queue the plan of a round (already validated). Returns its tasks."""
        self._t1, p, loaded = t1, problem.tasks, []
        for j, path in enumerate(plan.paths):
            sat, before = problem.satellites[j].name, (0.0, 0.0)
            queue = self._queues.setdefault(sat, _Queue())
            idx = [problem.index[x] for x in path]
            for k, n in enumerate(idx):
                used = plan_consumption(problem, j, idx[: k + 1])
                loaded.append(PlannedTask(
                    task_id=p.task_id[n], t=problem.t, sat=sat, target_id=target_ids[p.target[n]], cell_id=int(problem.cell[n]),
                    order=k, start_s=float(p.start_s[n]), end_s=float(p.start_s[n] + p.duration_s[n]),
                    off_nadir_deg=float(p.off_nadir_deg[n]), priority=float(problem.priority[n]),
                    memory=used[0] - before[0], energy_j=used[1] - before[1], controlled=controlled,
                ))
                queue.todo.append(loaded[-1])
                before = used
        return loaded

    def acquired(self, sat: str, target_id: str, t: float) -> None:
        """An image has been stored (called by the inner loop)."""
        cur = self._queues[sat].current if sat in self._queues else None
        if cur is None or cur.target_id != target_id or cur.t_image is not None:
            raise RuntimeError(f"unexpected image of {target_id} by {sat} at {t:.1f} s")
        cur.t_image = t

    def _close(self, task: PlannedTask, reason: str | None) -> None:
        task.reason = None if task.t_image is not None else reason
        self._on_done(task)

    def act(self, satellite, sim_time: float) -> tuple | None:
        """Next command of a satellite that asks for one; ``None`` = keep pointing."""
        q = self._queues.setdefault(satellite.name, _Queue())
        if q.current is not None:
            if sim_time < q.current.end_s - 1e-6:
                satellite.requires_retasking = False
                satellite.update_timed_terminal_event(q.current.end_s, info="end of the observation")
                return None
            full = satellite.dynamics.storage_level_fraction >= 0.999
            self._close(q.current, "storage_full" if full else "not_settled")
            q.current = None
        while q.todo and sim_time > q.todo[0].start_s:
            self._close(q.todo.popleft(), "late")  # the satellite was busy at t_p
        if q.todo and sim_time >= q.todo[0].start_s - self.lead_s:
            q.current = q.todo.popleft()
            return self._targets[q.current.target_id], q.current.start_s - sim_time
        until = min(q.todo[0].start_s - self.lead_s, self._t1) if q.todo else self._t1
        return self._idle(satellite, sim_time, until)

    @staticmethod
    def _idle(satellite, now: float, until: float) -> tuple[int, float]:
        """Downlink or charge until ``until``."""
        d = satellite.dynamics
        if d.storage_level > 0:
            if ground_station_visible(satellite, now) is not None:
                close = max(o["window"][1] for o in satellite.upcoming_opportunities if o["type"] == "ground_station" and o["window"][0] <= now)
                empty = now + d.storage_level / abs(d.transmitter.nodeBaudRate) + 2.0
                return ACTION_DOWNLINK, max(min(until, close, empty) - now, 1.0)
            opens = [o["window"][0] for o in satellite.upcoming_opportunities if o["type"] == "ground_station" and o["window"][0] > now]
            until = min([until, *opens])
        return ACTION_CHARGE, max(until - now, 1.0)

    def finish(self, lost: set[str]) -> None:
        """Close the tasks still open at the end of the episode."""
        for name in sorted(self._queues):
            q = self._queues[name]
            for task in ([q.current] if q.current is not None else []) + list(q.todo):
                self._close(task, "satellite_lost" if name in lost else "episode_end")
            q.current, q.todo = None, deque()
