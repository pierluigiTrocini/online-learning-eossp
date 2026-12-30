"""Physical check of the abstract level: its plans are executed again in BSK-RL.

An abstract episode gives one plan per round. The simulator follows them as they are, without
its own feedback: the plans already contain the history of the learner. What matters is how
many planned tasks become images, and how much reward is lost with the others.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from eosol.config.models import ScenarioConfig
from eosol.core.plan import Plan, RoundProblem
from eosol.logging.events import EventSink, MultiSink
from eosol.online.config import OnlineConfig
from eosol.online.runner import replay_learner
from eosol.seeding import SeedManager
from eosol.sim.builder import build_env
from eosol.sim.recorder import EpisodeRecorder, StepLoop
from eosol.sim.round_env import RoundEnv
from eosol.sim.tasks import TaskCatalog


class _PlanRows(EventSink):
    """Keeps the rows of the ``plans`` table."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def emit(self, table: str, row: dict[str, Any]) -> None:
        if table == "plans":
            self.rows.append(row)


def validate_plans(scenario: ScenarioConfig, online: OnlineConfig, learner: str, sink: EventSink | None = None) -> dict[str, Any]:
    """Run ``learner`` on the abstract instance, then its plans in the simulator.

    Args:
        scenario: Scenario the instance was extracted from, with the seed to check and
            ``features.joint_plan``.
        online: Experiment built by :func:`~eosol.bridge.extract.online_config`.
        learner: Label of a learner of the experiment, or ``known_theta`` for π*.
        sink: Receives the log of the simulated episode, for the viewer.

    Returns:
        Planned and executed tasks, causes of the missing ones, and the realized reward of the
        abstract episode against the one of the tasks that were physically executed.
    """
    if not scenario.features.joint_plan:
        raise ValueError("the scenario needs features.joint_plan")
    if online.nonstationarity != (scenario.nonstationarity if scenario.features.nonstationarity else None):
        raise ValueError("scenario and experiment have different priority events or energy budgets")
    history: list[tuple[RoundProblem, Plan]] = []
    world, results = replay_learner(online, scenario.seed, learner, lambda problem, plan, controlled: history.append((problem, plan)))

    seeds, rows = SeedManager(scenario.seed), _PlanRows()
    log = MultiSink([rows, sink] if sink is not None else [rows])
    built = build_env(scenario, seeds)
    recorder = EpisodeRecorder(scenario, built, log)
    recorder.start(seeds, f"replay:{learner}")
    built.env.reset(seed=seeds.bsk_seed)
    loop = StepLoop(scenario, built, recorder)
    env = RoundEnv(loop, scenario.horizon.n_rounds, TaskCatalog(scenario, built), joint_plan=True)
    env.reset()
    for _, plan in history:
        _, _, terminated, truncated, _ = env.step(plan)
        if terminated or truncated:
            break
    summary = recorder.finish(loop.sim_time, loop.stopped)
    built.env.close()

    done = {r["task_id"]: r["t_image"] for r in rows.rows if r["t_image"] is not None}
    served, reward = set(), 0.0
    for problem, plan in history:  # rounds in order: the first success of a target counts
        new = set()
        for x in plan.task_ids:
            n = problem.index[x]
            target = int(problem.tasks.target[n])
            o = world.outcomes.realize(x, int(problem.cell[n]), float(problem.tasks.off_nadir_deg[n]), problem.t)
            if x in done and o.success and target not in served:
                reward += float(problem.priority[n]) * o.quality
                new.add(target)
        served |= new
    n_planned = sum(len(plan.task_ids) for _, plan in history)
    out = dict(
        scenario=scenario.name, seed=scenario.seed, learner=learner, n_rounds=len(history), n_rounds_simulated=env.t,
        n_planned=n_planned, n_executed=len(done), executed_share=round(len(done) / n_planned, 6) if n_planned else None,
        not_executed=dict(Counter(r["reason"] for r in rows.rows if r["t_image"] is None)),
        max_image_delay_s=round(max((r["t_image"] - r["start_s"] for r in rows.rows if r["t_image"] is not None), default=0.0), 3),
        reward_abstract=round(sum(r.reward for r in results), 6), reward_executed=round(reward, 6),
    )
    log.close({**summary, "validation": out})
    return out
