"""Run one episode of the point-1 environment and emit its events.

The loop is event-driven like BSK-RL: each ``step`` ends when a satellite needs a new
task or after ``state_dt_s`` seconds; only satellites that need a new task receive an
action. Rows are emitted to an :class:`~eosol.logging.events.EventSink`.
"""

from __future__ import annotations

import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any, Callable

import numpy as np

from eosol.config.models import ScenarioConfig
from eosol.geometry import R_EQ_M, ecef_to_latlon, min_elevation_for_off_nadir, off_nadir_deg
from eosol.logging.events import EventSink
from eosol.policies.demo import ground_station_visible, make_policy
from eosol.seeding import STREAMS, SeedManager
from eosol.sim.builder import build_env
from eosol.sim.satellites import ACTION_DOWNLINK, ACTION_IMAGE_OFFSET, in_eclipse, opportunity_object_id

_PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=_PROJECT_ROOT, capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _r(x: float, nd: int = 6) -> float:
    return round(float(x), nd)


def _action_name(a: int) -> str:
    if a == 0:
        return "charge"
    if a == ACTION_DOWNLINK:
        return "downlink"
    return f"image_{a - ACTION_IMAGE_OFFSET}"


#: Storage fraction above which a missed image is attributed to a full memory.
_STORAGE_FULL = 0.999


class EpisodeStopped(Exception):
    """Raised by an ``on_step`` callback to end the episode early (e.g. live restart)."""


def _miss_reason(sat) -> str:
    """Why an Image action ended without the tasked target being acquired."""
    if not sat.is_alive():
        return "satellite_failed"
    if sat.dynamics.storage_level_fraction >= _STORAGE_FULL:
        return "storage_full"
    return "window_closed"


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
    env = built.env
    policy = make_policy(policy_name, seeds.generator("policy"), cfg.satellite.n_ahead_image)

    sink.start(
        dict(
            scenario=cfg.model_dump(mode="json"),
            seed=cfg.seed,
            stream_seeds={s: seeds.stream_seed(s) for s in STREAMS},
            policy=policy_name,
            round_period_s=built.round_period_s,
            time_limit_s=built.time_limit_s,
            satellites=[
                dict(
                    name=o.name, a_m=o.a_m, e=o.e, i_deg=o.i_deg, raan_deg=o.raan_deg, f_deg=o.f_deg,
                    image_min_elev_deg=_r(np.degrees(min_elevation_for_off_nadir(cfg.satellite.max_off_nadir_deg, o.altitude_m))),
                )
                for o in built.orbits
            ],
            ground_stations=[g.model_dump() for g in cfg.ground.stations],
            # drawing parameters for the viewer (log schema v1)
            epoch_utc=cfg.simulation.epoch_utc,
            earth_radius_m=R_EQ_M,
            state_dt_s=cfg.simulation.state_dt_s,
            max_off_nadir_deg=cfg.satellite.max_off_nadir_deg,
            gs_min_elev_deg=cfg.ground.min_elev_deg,
            versions=dict(
                python=platform.python_version(), bsk=version("bsk"), bsk_rl=version("bsk-rl"), eosol=version("eosol")
            ),
            git_commit=_git_commit(),
        )
    )
    for t in built.targets:
        sink.emit("targets", dict(target_id=t.target_id, cell_id=t.cell_id, class_id=t.cell_id, lat_deg=_r(t.lat_deg), lon_deg=_r(t.lon_deg), priority=_r(t.priority)))

    env.reset(seed=seeds.bsk_seed)
    t_wall_reset = time.perf_counter()
    sats = {s.name: s for s in env.satellites}
    last_action: dict[str, int] = {}
    open_image: dict[str, dict[str, Any]] = {}  # sat -> Image action still waiting for its outcome
    window_t1: dict[tuple, float] = {}  # (sat, type, object, t0) -> last emitted t1
    acquired: set[str] = set()
    n_steps = n_acq = n_dup = 0
    downlinked_bits = 0.0

    def emit_states(t: float) -> None:
        for name in env.agents:
            d = sats[name].dynamics
            r = np.asarray(d.r_BN_P, dtype=float)
            lat, lon = ecef_to_latlon(r)
            sink.emit(
                "states",
                dict(
                    t=_r(t, 3), sat=name,
                    r_ecef_m=[_r(v, 1) for v in r], lat_deg=_r(lat), lon_deg=_r(lon),
                    sigma_BN=[_r(v) for v in np.asarray(d.sigma_BN, dtype=float)],
                    battery=_r(d.battery_charge_fraction), storage=_r(d.storage_level_fraction),
                    eclipse=in_eclipse(sats[name]),
                ),
            )

    def emit_windows() -> None:
        """Emit access windows computed so far; a window extended by BSK-RL is emitted again
        with the same (sat, type, object, t0) and a larger t1 (the reader keeps the last)."""
        for name, sat in sats.items():
            for opp in sat.opportunities:
                w0, w1 = (float(x) for x in opp["window"])
                if w0 >= built.time_limit_s:
                    continue
                key = (name, opp["type"], opportunity_object_id(opp), _r(w0, 3))
                if window_t1.get(key) == _r(w1, 3):
                    continue
                window_t1[key] = _r(w1, 3)
                sink.emit("windows", dict(sat=name, type=key[1], object=key[2], t0=key[3], t1=_r(w1, 3)))

    def emit_outcome(name: str, t_end: float, result: str, reason: str | None) -> None:
        a = open_image.pop(name)
        sink.emit("outcomes", dict(sat=name, action="image", target_id=a["target_id"], t_start=a["t0"], t_end=_r(t_end, 3), result=result, reason=reason))

    emit_states(0.0)
    emit_windows()
    done = stopped = False
    if on_step is not None:
        try:
            on_step(0.0)
        except EpisodeStopped:
            stopped = True
    while not done and not stopped and env.agents:
        t0 = env.simulator.sim_time
        actions: dict[str, int] = {}
        storage_before = {n: float(sats[n].dynamics.storage_level) for n in env.agents}
        station_before = {n: ground_station_visible(sats[n], t0) for n in env.agents}
        for name in env.agents:
            sat = sats[name]
            if sat.requires_retasking:
                a = policy.act(sat, t0)
                actions[name] = a
                last_action[name] = a
                row = dict(t=_r(t0, 3), sat=name, action=_action_name(a), target_id=None)
                if a >= ACTION_IMAGE_OFFSET:
                    opps = sat.find_next_opportunities(n=a - ACTION_IMAGE_OFFSET + 1, types="target")
                    row["target_id"] = opps[-1]["object"].name if opps else None
                if name in open_image:  # the previous Image ended without acquiring its target
                    emit_outcome(name, t0, "missed", _miss_reason(sat))
                if row["target_id"] is not None:
                    open_image[name] = dict(t0=_r(t0, 3), target_id=row["target_id"])
                sink.emit("actions", row)
        _, _, terminated, truncated, _ = env.step(actions)
        n_steps += 1
        t1 = env.simulator.sim_time

        for name, sat in sats.items():
            if name not in storage_before:
                continue
            new = getattr(sat.data_store, "new_data", None)
            for tgt in sorted(getattr(new, "imaged", set()) or set(), key=lambda x: x.name):
                spec = built.target_by_id[tgt.name]
                dup = tgt.name in acquired
                acquired.add(tgt.name)
                n_acq += 1
                n_dup += int(dup)
                sink.emit(
                    "acquisitions",
                    dict(
                        t=_r(t1, 3), sat=name, target_id=tgt.name, cell_id=spec.cell_id,
                        off_nadir_deg=_r(off_nadir_deg(sat.dynamics.r_BN_P, tgt.r_LP_P), 4), duplicate=dup,
                    ),
                )
                if name in open_image and open_image[name]["target_id"] == tgt.name:
                    emit_outcome(name, t1, "done", None)
            drop = storage_before[name] - float(sat.dynamics.storage_level)
            if drop > 0 and last_action.get(name) == ACTION_DOWNLINK:
                downlinked_bits += drop
                sink.emit(
                    "downlinks",
                    dict(t0=_r(t0, 3), t1=_r(t1, 3), sat=name, station=station_before[name] or ground_station_visible(sat, t1), bits=_r(drop, 1), images=None),
                )
        emit_states(t1)
        emit_windows()
        done = any(terminated.values()) or any(truncated.values()) or t1 >= built.time_limit_s
        if on_step is not None:
            try:
                on_step(t1)
            except EpisodeStopped:
                stopped = True

    for name in sorted(open_image):  # still running when the episode ended
        emit_outcome(name, env.simulator.sim_time, "open", "stopped" if stopped else "episode_end")
    t_wall_end = time.perf_counter()
    sim_time = env.simulator.sim_time
    summary = dict(
        sim_time_s=_r(sim_time, 3),
        n_rounds_simulated=_r(sim_time / built.round_period_s, 4),
        n_steps=n_steps,
        n_acquisitions=n_acq,
        n_unique_targets=len(acquired),
        n_duplicates=n_dup,
        downlinked_bits=_r(downlinked_bits, 1),
        alive=sorted(n for n, sat in sats.items() if sat.is_alive()),
        stopped=stopped,
        timing=dict(
            build_and_reset_s=round(t_wall_reset - t_wall0, 3),
            episode_s=round(t_wall_end - t_wall_reset, 3),
            per_orbit_s=round((t_wall_end - t_wall_reset) / max(sim_time / built.round_period_s, 1e-9), 3),
        ),
    )
    env.close()
    sink.close(dict(summary))
    return summary
