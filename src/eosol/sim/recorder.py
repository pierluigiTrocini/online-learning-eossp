"""Episode recorder and inner simulation loop, shared by plain and round-based episodes.

:class:`EpisodeRecorder` turns the simulator state into log rows (see
:mod:`eosol.logging.events`) and keeps the episode counters. :class:`StepLoop` advances
BSK-RL up to a given time, asking a policy for an action whenever a satellite needs one.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from eosol.config.models import ScenarioConfig
from eosol.geometry import R_EQ_M, ecef_to_latlon, min_elevation_for_off_nadir, off_nadir_deg
from eosol.logging.events import EventSink
from eosol.policies.demo import DemoPolicy, ground_station_visible
from eosol.provenance import git_commit, package_versions
from eosol.seeding import STREAMS, SeedManager
from eosol.sim.builder import BuiltScenario
from eosol.sim.satellites import ACTION_DOWNLINK, ACTION_IMAGE_OFFSET, in_eclipse, opportunity_object_id

#: Storage fraction above which a missed image is attributed to a full memory.
_STORAGE_FULL = 0.999


class EpisodeStopped(Exception):
    """Raised by an ``on_step`` callback to end the episode early (e.g. live restart)."""


def rounded(x: float, nd: int = 6) -> float:
    """Value written to the log (fixed number of decimals)."""
    return round(float(x), nd)


_r = rounded


def _action_name(a: int | tuple) -> str:
    if isinstance(a, tuple):  # timed action of a joint plan
        return _action_name(a[0]) if isinstance(a[0], int) else "image"
    if a == 0:
        return "charge"
    if a == ACTION_DOWNLINK:
        return "downlink"
    return f"image_{a - ACTION_IMAGE_OFFSET}"


def _miss_reason(sat) -> str:
    """Why an Image action ended without the tasked target being acquired."""
    if not sat.is_alive():
        return "satellite_failed"
    if sat.dynamics.storage_level_fraction >= _STORAGE_FULL:
        return "storage_full"
    return "window_closed"


class EpisodeRecorder:
    """Emits the log rows of one episode and keeps its counters.

    Args:
        cfg: Validated scenario.
        built: Environment and eosol-side data of the scenario.
        sink: Receiver of the log rows.
    """

    def __init__(self, cfg: ScenarioConfig, built: BuiltScenario, sink: EventSink) -> None:
        self.cfg, self.built, self.sink = cfg, built, sink
        self.sats = {s.name: s for s in built.env.satellites}
        self.open_image: dict[str, dict[str, Any]] = {}  # sat -> Image action waiting for its outcome
        self._window_t1: dict[tuple, float] = {}  # (sat, type, object, t0) -> last emitted t1
        self._windows_seen: dict[str, tuple] = {}  # sat -> state of its windows when they were last read
        self._acquired: set[str] = set()
        self.n_steps = self.n_acq = self.n_dup = 0
        self.downlinked_bits = 0.0

    def start(self, seeds: SeedManager, policy_name: str, **extra: Any) -> None:
        """Metadata, with the ``extra`` ones, and static target catalogue."""
        cfg, built = self.cfg, self.built
        self.sink.start(
            dict(
                scenario=cfg.model_dump(mode="json"),
                seed=cfg.seed,
                stream_seeds={s: seeds.stream_seed(s) for s in STREAMS},
                policy=policy_name,
                **extra,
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
                versions=package_versions("bsk", "bsk-rl", "eosol"),
                git_commit=git_commit(),
            )
        )
        for t in built.targets:
            self.sink.emit("targets", dict(target_id=t.target_id, cell_id=t.cell_id, class_id=t.cell_id, lat_deg=_r(t.lat_deg), lon_deg=_r(t.lon_deg), priority=_r(t.priority), arrival_s=t.arrival_s, deadline_s=t.deadline_s))

    def states(self, t: float) -> None:
        # BSK-RL has no agents left at the time limit: the last row uses the satellites still alive
        for name in self.built.env.agents or [n for n, s in self.sats.items() if s.is_alive()]:
            d = self.sats[name].dynamics
            r = np.asarray(d.r_BN_P, dtype=float)
            lat, lon = ecef_to_latlon(r)
            self.sink.emit(
                "states",
                dict(
                    t=_r(t, 3), sat=name,
                    r_ecef_m=[_r(v, 1) for v in r], lat_deg=_r(lat), lon_deg=_r(lon),
                    sigma_BN=[_r(v) for v in np.asarray(d.sigma_BN, dtype=float)],
                    battery=_r(d.battery_charge_fraction), storage=_r(d.storage_level_fraction),
                    eclipse=in_eclipse(self.sats[name]),
                ),
            )

    def windows(self) -> None:
        """Emit access windows computed so far; a window extended by BSK-RL is emitted again
        with the same (sat, type, object, t0) and a larger t1 (the reader keeps the last).

        BSK-RL only changes them when it computes further ahead: nothing to read otherwise. With
        thousands of requests this scan at every step took most of the time of an episode.
        """
        for name, sat in self.sats.items():
            state = (sat.window_calculation_time, len(sat.opportunities))
            if self._windows_seen.get(name) == state:
                continue
            self._windows_seen[name] = state
            for opp in sat.opportunities:
                w0, w1 = (float(x) for x in opp["window"])
                if w0 >= self.built.time_limit_s:
                    continue
                key = (name, opp["type"], opportunity_object_id(opp), _r(w0, 3))
                if self._window_t1.get(key) == _r(w1, 3):
                    continue
                self._window_t1[key] = _r(w1, 3)
                self.sink.emit("windows", dict(sat=name, type=key[1], object=key[2], t0=key[3], t1=_r(w1, 3)))

    def outcome(self, name: str, t_end: float, result: str, reason: str | None) -> None:
        a = self.open_image.pop(name)
        self.sink.emit("outcomes", dict(sat=name, action="image", target_id=a["target_id"], t_start=a["t0"], t_end=_r(t_end, 3), result=result, reason=reason))

    def action(self, name: str, a: int | tuple, t0: float) -> None:
        """Action ``a`` given to satellite ``name`` at ``t0`` (before the simulator step)."""
        sat = self.sats[name]
        row = dict(t=_r(t0, 3), sat=name, action=_action_name(a), target_id=None)
        if isinstance(a, tuple):
            row["target_id"] = None if isinstance(a[0], int) else a[0].name
        elif a >= ACTION_IMAGE_OFFSET:
            opps = sat.find_next_opportunities(n=a - ACTION_IMAGE_OFFSET + 1, types="target")
            row["target_id"] = opps[-1]["object"].name if opps else None
        if name in self.open_image:  # the previous Image ended without acquiring its target
            self.outcome(name, t0, "missed", _miss_reason(sat))
        if row["target_id"] is not None:
            self.open_image[name] = dict(t0=_r(t0, 3), target_id=row["target_id"])
        self.sink.emit("actions", row)

    def acquisitions(self, name: str, t1: float) -> list[str]:
        """Log the images stored in the last step and return their targets."""
        sat, found = self.sats[name], []
        new = getattr(sat.data_store, "new_data", None)
        for tgt in sorted(getattr(new, "imaged", set()) or set(), key=lambda x: x.name):
            spec = self.built.target_by_id[tgt.name]
            dup = tgt.name in self._acquired
            self._acquired.add(tgt.name)
            found.append(tgt.name)
            self.n_acq += 1
            self.n_dup += int(dup)
            self.sink.emit(
                "acquisitions",
                dict(
                    t=_r(t1, 3), sat=name, target_id=tgt.name, cell_id=spec.cell_id,
                    off_nadir_deg=_r(off_nadir_deg(sat.dynamics.r_BN_P, tgt.r_LP_P), 4), duplicate=dup,
                ),
            )
            if name in self.open_image and self.open_image[name]["target_id"] == tgt.name:
                self.outcome(name, t1, "done", None)
        return found

    def downlink(self, name: str, t0: float, t1: float, bits: float, station: str | None) -> None:
        self.downlinked_bits += bits
        self.sink.emit(
            "downlinks",
            dict(t0=_r(t0, 3), t1=_r(t1, 3), sat=name, station=station or ground_station_visible(self.sats[name], t1), bits=_r(bits, 1), images=None),
        )

    def finish(self, sim_time: float, stopped: bool) -> dict[str, Any]:
        """Close the pending outcomes and return the summary (without timing)."""
        for name in sorted(self.open_image):  # still running when the episode ended
            self.outcome(name, sim_time, "open", "stopped" if stopped else "episode_end")
        return dict(
            sim_time_s=_r(sim_time, 3),
            n_rounds_simulated=_r(sim_time / self.built.round_period_s, 4),
            n_steps=self.n_steps,
            n_acquisitions=self.n_acq,
            n_unique_targets=len(self._acquired),
            n_duplicates=self.n_dup,
            downlinked_bits=_r(self.downlinked_bits, 1),
            alive=sorted(n for n, sat in self.sats.items() if sat.is_alive()),
            stopped=stopped,
        )


class StepLoop:
    """Event-driven inner loop: each BSK-RL ``step`` ends when a satellite needs a new task,
    after ``state_dt_s`` seconds, or at the end time of :meth:`advance`.

    Attributes:
        finished: BSK-RL ended the episode (a satellite was lost, or the time limit).
        stopped: ``on_step`` raised :class:`EpisodeStopped`.
    """

    def __init__(self, cfg: ScenarioConfig, built: BuiltScenario, recorder: EpisodeRecorder, on_step: Callable[[float], None] | None = None) -> None:
        self.cfg, self.built, self.rec = cfg, built, recorder
        self.env = built.env
        self.on_step = on_step
        self.finished = self.stopped = False
        self.on_acquisition: Callable[[str, str, float], None] | None = None  # (satellite, target, time)
        self.on_downlink: Callable[[str, float, float], None] | None = None  # (satellite, bits, time)
        self._last_action: dict[str, Any] = {}

    @property
    def sim_time(self) -> float:
        return self.env.simulator.sim_time

    @property
    def running(self) -> bool:
        return not self.finished and not self.stopped and bool(self.env.agents)

    @property
    def satellite_lost(self) -> bool:
        return not all(s.is_alive() for s in self.rec.sats.values())

    def begin(self) -> None:
        """Log the initial state (after ``env.reset``)."""
        self.rec.states(0.0)
        self.rec.windows()
        self._notify(0.0)

    def _notify(self, t: float) -> None:
        if self.on_step is not None:
            try:
                self.on_step(t)
            except EpisodeStopped:
                self.stopped = True

    def advance(self, policy: DemoPolicy, t_end: float) -> None:
        """Run until ``t_end`` [s] (reached within one simulator tick) or until the episode ends.

        Tasks in progress at ``t_end`` are not interrupted: they go on at the next call.
        """
        while self.running and self.sim_time < t_end:
            self._step(policy, t_end)

    def _step(self, policy: DemoPolicy, t_end: float) -> None:
        env, rec, sats = self.env, self.rec, self.rec.sats
        t0 = self.sim_time
        # read by BSK-RL at every run: the step never goes past t_end (rounded up to a tick)
        env.simulator.max_step_duration = min(self.cfg.simulation.state_dt_s, t_end - t0)
        actions: dict[str, Any] = {}
        storage_before = {n: float(sats[n].dynamics.storage_level) for n in env.agents}
        station_before = {n: ground_station_visible(sats[n], t0) for n in env.agents}
        for name in env.agents:
            if sats[name].requires_retasking:
                a = policy.act(sats[name], t0)
                if a is None:  # keep the current pointing
                    continue
                actions[name], self._last_action[name] = a, a[0] if isinstance(a, tuple) else a
                rec.action(name, a, t0)
        _, _, terminated, truncated, _ = env.step(actions)
        rec.n_steps += 1
        t1 = self.sim_time

        for name, sat in sats.items():
            if name not in storage_before:
                continue
            for target_id in rec.acquisitions(name, t1):
                if self.on_acquisition is not None:
                    self.on_acquisition(name, target_id, t1)
            drop = storage_before[name] - float(sat.dynamics.storage_level)
            if drop > 0 and self._last_action.get(name) == ACTION_DOWNLINK:
                rec.downlink(name, t0, t1, drop, station_before[name])
                if self.on_downlink is not None:
                    self.on_downlink(name, drop, t1)
        rec.states(t1)
        rec.windows()
        self.finished = any(terminated.values()) or any(truncated.values()) or t1 >= self.built.time_limit_s
        self._notify(t1)
