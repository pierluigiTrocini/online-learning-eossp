"""Run one episode with a demonstration policy and emit its events.

With ``features.round_env`` off the episode is one uninterrupted run; with the flag on it
advances one round at a time through :class:`~eosol.sim.round_env.RoundEnv` (R1);
``features.cells`` adds the task catalogue of each round (R2).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

from eosol.config.models import ScenarioConfig
from eosol.logging.events import EventSink
from eosol.policies.demo import make_policy
from eosol.seeding import SeedManager
from eosol.sim.builder import build_env
from eosol.sim.recorder import EpisodeRecorder, EpisodeStopped, StepLoop
from eosol.sim.round_env import RoundEnv
from eosol.sim.tasks import TaskCatalog

__all__ = ["EpisodeStopped", "run_episode"]


def run_episode(
    cfg: ScenarioConfig,
    sink: EventSink,
    policy_name: str = "greedy",
    seed_overrides: dict[str, int] | None = None,
    vizard_dir: str | Path | None = None,
    on_step: Callable[[float], None] | None = None,
) -> dict[str, Any]:
    """Run one episode of ``cfg`` with seed ``cfg.seed`` and return the summary.

    Args:
        cfg: Validated scenario (``cfg.seed`` is the master seed).
        sink: Receiver of the log rows.
        policy_name: ``"greedy"`` or ``"random"``.
        seed_overrides: Per-stream seeds (e.g. ``{"policy": 1}``).
        vizard_dir: Folder for Vizard files, if enabled.
        on_step: Called after every simulator step with the simulated time [s], once the
            step's rows have been emitted. It may block (pacing, pause) but must not touch
            the environment; raising :class:`EpisodeStopped` ends the episode cleanly.
    """
    t_wall0 = time.perf_counter()
    seeds = SeedManager(cfg.seed, seed_overrides)
    built = build_env(cfg, seeds, vizard_dir=vizard_dir)
    policy = make_policy(policy_name, seeds.generator("policy"), cfg.satellite.n_ahead_image)
    recorder = EpisodeRecorder(cfg, built, sink)
    recorder.start(seeds, policy_name)
    built.env.reset(seed=seeds.bsk_seed)
    catalog = TaskCatalog(cfg, built) if cfg.features.cells else None
    t_wall_reset = time.perf_counter()

    loop = StepLoop(cfg, built, recorder, on_step)
    if cfg.features.round_env:
        env = RoundEnv(loop, cfg.horizon.n_rounds, catalog)
        _, info = env.reset()
        over = info["stopped"]
        while not over:
            _, _, terminated, truncated, _ = env.step(policy)
            over = terminated or truncated
    else:
        loop.begin()
        loop.advance(policy, built.time_limit_s)

    summary = recorder.finish(loop.sim_time, loop.stopped)
    t_wall_end = time.perf_counter()
    summary["timing"] = dict(
        build_and_reset_s=round(t_wall_reset - t_wall0, 3),
        episode_s=round(t_wall_end - t_wall_reset, 3),
        per_orbit_s=round((t_wall_end - t_wall_reset) / max(loop.sim_time / built.round_period_s, 1e-9), 3),
    )
    built.env.close()
    sink.close(dict(summary))
    return summary
