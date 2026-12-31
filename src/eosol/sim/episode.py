"""Run one episode with a policy or a learner and emit its events.

With ``features.round_env`` off the episode is one uninterrupted run; with the flag on it
advances one round at a time through :class:`~eosol.sim.round_env.RoundEnv` (R1);
``features.cells`` adds the task catalogue of each round (R2). With ``features.joint_plan``
the policy returns one plan per round for the whole constellation (R3): it is a learner of
:mod:`eosol.core.learners` with the greedy oracle, and it learns from the feedback that reaches
the ground.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

from eosol.config.models import GreedySpec, ScenarioConfig
from eosol.core.emergency import EmergencyChannel
from eosol.core.outcomes import OutcomeModel
from eosol.core.theta import make_theta
from eosol.logging.events import EventSink
from eosol.policies.demo import make_policy
from eosol.policies.plans import DEMOS, REFERENCE, PolicySpec, check_policy, make_plan_policy, policy_label
from eosol.policies.state import load_state, save_state
from eosol.seeding import SeedManager
from eosol.sim.builder import build_env
from eosol.sim.recorder import EpisodeRecorder, EpisodeStopped, StepLoop
from eosol.sim.regret import RegretMeter, load_reference, save_reference
from eosol.sim.round_env import RoundEnv
from eosol.sim.tasks import TaskCatalog

__all__ = ["EpisodeStopped", "run_episode"]


def make_outcomes(cfg: ScenarioConfig, seeds: SeedManager) -> OutcomeModel:
    """True outcome model of the scenario. Same seed, prior and K: same θ as the abstract level."""
    change = cfg.nonstationarity if cfg.features.nonstationarity else None
    return OutcomeModel(cfg.outcomes, seeds, make_theta(cfg.outcomes, change, seeds, cfg.cells.n_classes, cfg.horizon.n_rounds))


def run_episode(
    cfg: ScenarioConfig,
    sink: EventSink,
    policy: PolicySpec = "greedy",
    seed_overrides: dict[str, int] | None = None,
    vizard_dir: str | Path | None = None,
    on_step: Callable[[float], None] | None = None,
    load_from: str | Path | None = None,
    save_to: str | Path | None = None,
    references: str | Path | None = None,
) -> dict[str, Any]:
    """Run one episode of ``cfg`` with seed ``cfg.seed`` and return the summary.

    Args:
        cfg: Validated scenario (``cfg.seed`` is the master seed).
        sink: Receiver of the log rows.
        policy: ``"greedy"``, ``"random"``, ``"known_theta"`` (π*) or the description of a learner.
            All but the first two need ``joint_plan`` and ``ground_reward``.
        seed_overrides: Per-stream seeds (e.g. ``{"policy": 1}``).
        vizard_dir: Folder for Vizard files, if enabled.
        on_step: Called after every simulator step with the simulated time [s], once the
            step's rows have been emitted. It may block (pacing, pause) but must not touch
            the environment; raising :class:`EpisodeStopped` ends the episode cleanly.
        load_from: State from which the learner starts (:mod:`eosol.policies.state`).
        save_to: File for the state of the learner at the end. The outcomes still in flight
            are not in it.
        references: Folder of the finished episodes of π* (:mod:`eosol.sim.regret`). An episode
            of π* is added to it; any other one looks there for its trajectory regret.
    """
    check_policy(policy, cfg)
    t_wall0 = time.perf_counter()
    seeds = SeedManager(cfg.seed, seed_overrides)
    built = build_env(cfg, seeds, vizard_dir=vizard_dir)
    joint = cfg.features.joint_plan
    outcomes, oracle, label = make_outcomes(cfg, seeds) if cfg.features.ground_reward else None, GreedySpec(), policy_label(policy)
    learner = None if policy in DEMOS else {"kind": policy} if isinstance(policy, str) else policy.model_dump(mode="json")
    actor = make_plan_policy(policy, cfg, seeds, outcomes, oracle) if joint else make_policy(policy, seeds.generator("policy"), cfg.satellite.n_ahead_image)
    warm_start = None
    if load_from is not None or save_to is not None:
        if not joint or not hasattr(actor.learner, "state_dict"):  # before the simulation, not after it
            raise ValueError(f"policy {label!r} has no state to save or load: it does not learn")
        warm_start = load_state(load_from, actor, cfg) if load_from is not None else None
    recorder = EpisodeRecorder(cfg, built, sink)
    recorder.start(seeds, label, learner=learner, oracle=oracle.model_dump(mode="json") if joint else None, warm_start=warm_start)
    built.env.reset(seed=seeds.bsk_seed)
    catalog = TaskCatalog(cfg, built) if cfg.features.cells else None
    t_wall_reset = time.perf_counter()

    loop = StepLoop(cfg, built, recorder, on_step)
    if cfg.features.round_env:
        env = RoundEnv(
            loop, cfg.horizon.n_rounds, catalog, joint_plan=joint,
            outcomes=outcomes,
            emergency=EmergencyChannel(cfg.emergency, seeds, cfg.horizon.n_rounds) if cfg.features.emergency else None,
        )
        if joint and outcomes is not None:
            known = load_reference(references, cfg, seeds, oracle) if references is not None and policy != REFERENCE else None
            env.meter = RegretMeter(outcomes, actor, env.problems.target_ids, known)
        obs, info = env.reset()
        over = info["stopped"]
        while not over:
            action = actor if not joint else actor.plan(obs["problem"]) if obs["controlled"] else None
            obs, feedback, terminated, truncated, _ = env.step(action)
            if joint:
                actor.update(feedback)
            over = terminated or truncated
    else:
        loop.begin()
        loop.advance(actor, built.time_limit_s)

    if save_to is not None:
        save_state(save_to, actor, cfg, env.t + 1)
    summary = recorder.finish(loop.sim_time, loop.stopped)
    if joint:
        summary.update(n_planned=env.n_planned, n_executed=env.n_executed)
    if joint and env.ground is not None:
        g = env.ground
        summary.update(reward=round(g.reward, 6), n_successes=g.n_successes, n_late=g.n_late, regret=env.meter.summary())
        if policy == REFERENCE and references is not None and not loop.stopped and len(env.meter.rows) == cfg.horizon.n_rounds:
            save_reference(references, cfg, seeds, oracle, env.meter)
    t_wall_end = time.perf_counter()
    summary["timing"] = dict(
        build_and_reset_s=round(t_wall_reset - t_wall0, 3),
        episode_s=round(t_wall_end - t_wall_reset, 3),
        per_orbit_s=round((t_wall_end - t_wall_reset) / max(loop.sim_time / built.round_period_s, 1e-9), 3),
    )
    built.env.close()
    sink.close(dict(summary))
    return summary
