"""Do the two levels agree? A learner of the simulator, repeated in the abstract level.

The abstract episode has the same instance, seeds and learner, and every outcome arrives with the
delay that the ground segment gave it. If every planned task was executed the plans must be the
same. A task lost in the simulator, which the abstract level executes, is the only cause of a
difference: from there on the two learners know different things.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from eosol.bridge.extract import extract_instance, online_config
from eosol.config.models import ScenarioConfig
from eosol.core.learners import KnownTheta, make_learner
from eosol.core.milp import make_oracle
from eosol.online.runner import make_world, run_episode
from eosol.policies.plans import REFERENCE, parse_policy
from eosol.seeding import STREAMS, SeedManager


def compare_levels(log: dict[str, Any]) -> dict[str, Any]:
    """Repeat the episode of ``log`` (:func:`~eosol.logging.episode_log.read_log`) and compare it.

    Returns:
        ``first_different`` round, or ``None``; ``lost_before``, the planned tasks without an
        outcome in the rounds before it; ``explained``, false when the plans differ and nothing was
        lost; the largest difference of value and regret per round in the rounds before it.
    """
    meta = log["meta"]
    if meta.get("learner") is None:
        raise ValueError("the episode has no learner to repeat")
    if meta["warm_start"] is not None or log["summary"]["stopped"]:
        raise ValueError("only complete episodes that start from nothing can be repeated")
    cfg = ScenarioConfig.model_validate(meta["scenario"])
    seeds, h = SeedManager(cfg.seed), cfg.horizon.n_rounds
    if meta["stream_seeds"] != {s: seeds.stream_seed(s) for s in STREAMS} or len(log["regret"]) != h:
        raise ValueError("the episode was stopped early, or run with other random streams")
    policy = REFERENCE if meta["learner"] == {"kind": REFERENCE} else parse_policy(meta["learner"])
    delay = {r["task_id"]: h if r["t_feedback"] is None else r["t_feedback"] - r["t"] - 1 for r in log["feedback"]}

    with tempfile.TemporaryDirectory() as folder:
        extract_instance(cfg).save(Path(folder) / f"seed{cfg.seed:03d}")
        own = {} if policy == REFERENCE else {"learners": [policy]}
        online = online_config(cfg, folder, range(cfg.seed, cfg.seed + 1), **own)
        world = make_world(online, seeds)
    learner = KnownTheta(world.outcomes) if policy == REFERENCE else make_learner(policy, cfg.outcomes, cfg.cells.n_classes, seeds)
    oracle, plans = make_oracle(online.oracle), {}
    # a task that only the abstract level plans has no measured delay: the plans already differ
    results = run_episode(
        world.instance, world.outcomes, learner, oracle, delay=lambda x: delay.get(x, 0), emergency=world.emergency,
        on_plan=lambda problem, plan, controlled: plans.update({problem.t: set(plan.task_ids)}), benchmark=oracle,
    )

    simulated: dict[int, set[str]] = {t: set() for t in plans}
    for r in log["plans"]:
        simulated[r["t"]].add(r["task_id"])
    first = next((t for t in sorted(plans) if plans[t] != simulated[t]), None)
    until = h + 1 if first is None else first
    reasons = {r["task_id"]: r["reason"] for r in log["plans"] if r["status"] == "not_executed"}
    lost = [dict(t=r["t"], task_id=r["task_id"], reason=reasons.get(r["task_id"], "late")) for r in log["feedback"] if r["status"] == "not_executed"]
    before = [x for x in lost if x["t"] < until]
    same = [(r, s) for r, s in zip(log["regret"], results, strict=True) if r["t"] < until]
    return dict(
        scenario=cfg.name, seed=cfg.seed, learner=meta["policy"], n_rounds=h, n_planned=len(log["plans"]), n_lost=len(lost),
        first_different=first, lost_before=before, explained=first is None or bool(before),
        max_value_difference=max((abs(r["value"] - s.mean_reward) for r, s in same), default=0.0),
        max_regret_difference=max((abs(r["per_round_regret"] - s.per_round_regret) for r, s in same), default=0.0),
    )
