"""R1: decision rounds of fixed duration Π (one orbit) on top of the BSK-RL environment.

Round t = 1..T covers W_t = [(t−1)Π, tΠ). One :meth:`RoundEnv.step` is one round; inside it
BSK-RL advances with its own event-driven steps. Boundaries are absolute multiples of Π,
but the simulator only stops on its ticks (``sim_rate_s``): a round ends at most one tick
after tΠ and the difference does not accumulate.
"""

from __future__ import annotations

from typing import Any

from eosol.core.emergency import EmergencyChannel
from eosol.core.outcomes import Feedback, OutcomeModel
from eosol.core.plan import Plan, plan_consumption, validate_plan
from eosol.policies.demo import DemoPolicy
from eosol.sim.executor import PlanExecutor, PlannedTask
from eosol.sim.ground import GroundSegment
from eosol.sim.learning import cell_rows, choice_rows, number
from eosol.sim.problem import ProblemBuilder
from eosol.sim.recorder import StepLoop, rounded
from eosol.sim.regret import RegretMeter
from eosol.sim.tasks import Task, TaskCatalog


class RoundEnv:
    """Single-agent environment whose step is one round.

    With ``features.joint_plan`` (R3) the action is a :class:`~eosol.core.plan.Plan` for the
    whole constellation; without it, a demonstration policy that is asked for an action
    whenever a satellite needs one. The round boundary does not interrupt tasks in progress:
    a task belongs to the round in which it starts.

    Args:
        loop: Inner loop on an environment that has already been reset.
        n_rounds: T, number of rounds of the episode.
        catalog: Task catalogue (R2, ``features.cells``), or ``None``.
        joint_plan: Accept joint plans (R3); needs the catalogue.
        outcomes: True outcome model: the reward is computed on the ground (R4). ``None``
            = no outcomes and no feedback; it needs ``joint_plan``.
        emergency: Channel that imposes the plan of some rounds (R6), or ``None``.

    Attributes:
        meter: Judge of the plans, for the regret; set it before the first step. It needs ``outcomes``.
    """

    def __init__(
        self, loop: StepLoop, n_rounds: int, catalog: TaskCatalog | None = None, joint_plan: bool = False,
        outcomes: OutcomeModel | None = None, emergency: EmergencyChannel | None = None,
    ) -> None:
        self.loop, self.n_rounds = loop, n_rounds
        self.period_s = loop.built.round_period_s
        self.t = 0  # last completed (or interrupted) round
        self._over = True
        self.catalog = catalog
        self._tasks: list[Task] = []  # tasks of the next round
        self._problem = None  # RoundProblem of the next round (R3)
        self.executor: PlanExecutor | None = None
        self.n_planned = self.n_executed = 0
        self.meter: RegretMeter | None = None
        if joint_plan:
            self.problems = ProblemBuilder(loop.cfg, loop.built)
            targets = {t.name: t for t in loop.env.scenario.targets}
            self.executor = PlanExecutor(loop.cfg.satellite, targets, self._task_done)
            loop.on_acquisition = self.executor.acquired
        self.ground: GroundSegment | None = None
        self._outcomes, self._emergency = outcomes, emergency
        if outcomes is not None:
            g, bits = loop.cfg.ground, {n: float(s.sat_args["instrumentBaudRate"]) for n, s in loop.rec.sats.items()}
            self.ground = GroundSegment(outcomes, bits, lambda row: loop.rec.sink.emit("feedback", row), g.max_delay_rounds, g.check_rounds)
            loop.on_downlink = lambda sat, b, time: self.ground.downlinked(sat, b, time, self.t + 1)

    def _task_done(self, task: PlannedTask) -> None:
        """A planned task has been executed or lost."""
        self.n_executed += task.t_image is not None
        self.loop.rec.sink.emit("plans", task.row())
        if self.ground is not None:
            self.ground.task_done(task)
        if self.meter is not None and task.t_image is None:
            self.meter.not_executed(task.task_id)

    def _resources(self) -> dict[str, dict[str, float]]:
        return {
            name: dict(battery=rounded(s.dynamics.battery_charge_fraction), storage=rounded(s.dynamics.storage_level_fraction))
            for name, s in self.loop.rec.sats.items()
        }

    def _obs(self) -> dict[str, Any]:
        """Observation of the next round: index, nominal bounds, satellite resources and tasks.

        The tasks exclude the targets in D_t and in V_t, as in the abstract level. Without
        ground reward (R4) both are empty, so a target already imaged stays available.
        """
        t, closed = self.t + 1, self.ground.known | self.ground.in_flight if self.ground is not None else frozenset()
        self._tasks = [] if self.catalog is None or self._over else self.catalog.tasks_of_round(t, closed)
        obs = dict(t=t, t0=(t - 1) * self.period_s, t1=t * self.period_s, satellites=self._resources(), tasks=self._tasks)
        if self.executor is not None:
            obs["problem"] = self._problem = None if self._over else self.problems.build(t, self._tasks)
            obs["controlled"] = self._controls(t)
        return obs

    def reset(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Log the initial state and return ``(obs, info)`` of round 1. Call it once."""
        if self.t or not self._over:
            raise RuntimeError("RoundEnv runs one episode: build a new one to restart")
        self.loop.begin()
        self._over = self.loop.stopped
        return self._obs(), dict(t=0, stopped=self.loop.stopped)

    def _controls(self, t: int) -> bool:
        """t ∉ E: the learner decides the plan."""
        return self._emergency is None or self._emergency.controls(t)

    def _load(self, plan: Plan | None, t1: float) -> dict[str, Any]:
        """Validate the plan and hand it to the executor. Returns the planned consumption.

        In a round of E the plan of the learner is ignored and replaced by the imposed one.
        """
        prob = self._problem
        controlled = self._controls(prob.t)
        if not controlled:
            plan, urgent = self._emergency.plan(prob)
            self.loop.rec.sink.emit("emergencies", dict(t=prob.t, deadline_s=rounded(t1, 3), urgent=urgent, n_planned=len(plan.task_ids)))
        validate_plan(prob, plan)
        if self.meter is not None:
            self._log_learning(self.meter.planned(prob, plan, controlled, self.ground.served))
        tasks = self.executor.load(prob, plan, self.problems.target_ids, t1, controlled)
        if self.ground is not None:
            self.ground.planned(tasks)
        self.problems.commit(prob, plan)
        self.n_planned += len(tasks)
        used = [plan_consumption(prob, j, [prob.index[x] for x in path]) for j, path in enumerate(plan.paths)]
        return dict(controlled=controlled, n_planned=len(tasks), planned=[
            dict(sat=s.name, memory=rounded(m), energy_j=rounded(e, 3), energy_budget_j=rounded(b, 3))
            for s, (m, e), b in zip(prob.satellites, used, prob.energy_budget)
        ])

    def _log_learning(self, regret: dict[str, Any]) -> None:
        """What the learner knew, why it chose and what the plan is worth."""
        t, policy, emit = regret["t"], self.meter.policy, self.loop.rec.sink.emit
        for row in cell_rows(policy, t, self.meter.outcomes.theta.theta(t)):
            emit("learner_cells", row)
        for row in choice_rows(policy) if regret["controlled"] else []:
            emit("choices", row)
        emit("regret", {k: number(v) if isinstance(v, float) else v for k, v in regret.items()})

    def step(self, action_round: DemoPolicy | Plan | None) -> tuple[dict[str, Any], list[Feedback], bool, bool, dict[str, Any]]:
        """Run the next round.

        Args:
            action_round: The joint plan of the round (an infeasible one raises
                :class:`~eosol.core.plan.InfeasiblePlan` before anything moves), or a demo
                policy when joint plans are off. Ignored in the rounds of the emergency
                channel, announced by ``obs["controlled"]``: it may be ``None`` there.

        Returns:
            ``(obs, feedback, terminated, truncated, info)``: observation of the following
            round; feedback available at the start of that round (A15), empty without ground
            reward; ``terminated``
            when a satellite is lost; ``truncated`` after round T or an early stop;
            ``info["t"]`` is the round just run and ``info["controlled"]`` tells if the
            learner decided it.
        """
        if self._over:
            raise RuntimeError("the episode is over (or reset() was not called)")
        loop, rec = self.loop, self.loop.rec
        t = self.t + 1
        t1, controlled = t * self.period_s, self._controls(t)
        planned: dict[str, Any] = {}
        if self.executor is not None:
            planned, action_round = self._load(action_round, t1), self.executor
        if self._outcomes is not None:
            rec.sink.emit("theta", dict(t=t, theta=[rounded(x) for x in self._outcomes.theta.theta(t)]))
        for p in self._tasks:
            rec.sink.emit("tasks", p.row())
        t_start, n_acq, before = loop.sim_time, rec.n_acq, self._resources()
        loop.advance(action_round, t1)
        after, complete = self._resources(), loop.sim_time >= t1
        rec.sink.emit(
            "rounds",
            dict(
                t=t, t0=rounded((t - 1) * self.period_s, 3), t1=rounded(t1, 3),
                t_start=rounded(t_start, 3), t_end=rounded(loop.sim_time, 3), complete=complete,
                n_acquisitions=rec.n_acq - n_acq,
                satellites=[
                    dict(sat=n, battery_start=before[n]["battery"], battery_end=after[n]["battery"],
                         storage_start=before[n]["storage"], storage_end=after[n]["storage"])
                    for n in rec.sats
                ],
                **planned,
            ),
        )
        self.t = t
        terminated = loop.satellite_lost
        truncated = t >= self.n_rounds or loop.stopped
        self._over = terminated or truncated
        if self._over and self.executor is not None:
            self.executor.finish({n for n, s in rec.sats.items() if not s.is_alive()})
        feedback = self.ground.deliver(t) if self.ground is not None else []
        if self._over and self.ground is not None:
            self.ground.finish()
        return self._obs(), feedback, terminated, truncated, dict(t=t, complete=complete, stopped=loop.stopped, controlled=controlled)
