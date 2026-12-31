"""Shared state of the live server: subscribers, pacing, control, episode loop.

Threads: one simulation thread (:meth:`LiveHub.run_forever`) and the HTTP threads
(subscribe, control, scenario). All shared state is guarded by ``self.cond``.

Pacing never changes the simulation: :meth:`on_step` only waits between steps, so an
episode streamed at any speed (or paused) produces the same log as an offline run.
"""

from __future__ import annotations

import json
import queue
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from eosol.config.models import ScenarioConfig
from eosol.logging.episode_log import LogSink
from eosol.logging.events import MultiSink
from eosol.live.stream_sink import StreamSink
from eosol.policies.plans import DEMOS, PolicySpec, check_policy, make_plan_policy, parse_policy, policy_label
from eosol.policies.state import list_states, load_state
from eosol.seeding import SeedManager
from eosol.sim.episode import EpisodeStopped, run_episode

#: Max messages queued for one subscriber before it is dropped (it reconnects and gets a snapshot).
QUEUE_MAX = 100_000
#: [s] longest uninterrupted wait, so pause/speed/restart act quickly.
WAIT_SLICE_S = 0.2


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"


class LiveHub:
    """Runs episodes one after another and fans their events out to SSE subscribers.

    Args:
        cfg: Initial scenario (``cfg.seed`` is the master seed).
        policy: Name of a policy, or description of a learner.
        speed: Simulated seconds per real second, or ``None`` for as fast as possible.
        paused: Start paused.
        runs_root: Folder that receives ``live/<run>/`` logs. The initial states of the learners are
            the files of its ``states/`` folder, the episodes of π* those of ``reference/``.
    """

    def __init__(self, cfg: ScenarioConfig, policy: PolicySpec = "greedy", speed: float | None = 60.0,
                 paused: bool = False, runs_root: str | Path = "runs") -> None:
        check_policy(parse_policy(policy) if isinstance(policy, str) else policy, cfg)
        self.cond = threading.Condition()
        self.cfg, self.policy, self.speed, self.paused = cfg, policy, speed, paused
        self.runs_root = Path(runs_root)
        self.state: str | None = None  # file of ``states/`` from which the learner starts
        self.subs: list[queue.Queue] = []
        self.episode_id = 0
        self.meta: dict | None = None
        self.rows: list[list[Any]] = []
        self.t = 0.0
        self.done = False
        self.error: str | None = None
        self.run_dir: Path | None = None
        self.summary: dict | None = None
        self._pending: dict | None = None  # requested restart: {"cfg", "policy", "state"}
        self._shutdown = False
        self._anchor: tuple[float, float, float] | None = None  # (wall, sim, speed)
        self._thread: threading.Thread | None = None
        self.stream = StreamSink(self)

    # ------------------------------------------------------------------ status / fan-out
    def status(self) -> dict[str, Any]:
        with self.cond:
            return dict(
                episode_id=self.episode_id, paused=self.paused, speed="max" if self.speed is None else self.speed,
                t=self.t, done=self.done, seed=self.cfg.seed, policy=policy_label(self.policy), scenario=self.cfg.name,
                learner=None if self.policy in DEMOS else {"kind": self.policy} if isinstance(self.policy, str) else self.policy.model_dump(mode="json"),
                load_state=self.state,
                run_dir=str(self.run_dir) if self.run_dir else None, error=self.error,
            )

    def _broadcast(self, text: str) -> None:
        for q in list(self.subs):
            try:
                q.put_nowait(text)
            except queue.Full:  # too slow: drop it, the browser reconnects and gets a snapshot
                self.subs.remove(q)

    def _broadcast_status(self) -> None:
        self._broadcast(_sse("status", self.status()))

    def subscribe(self) -> queue.Queue:
        """New subscriber queue, pre-filled with a snapshot of the current episode."""
        q: queue.Queue = queue.Queue(maxsize=QUEUE_MAX)
        with self.cond:
            q.put(_sse("status", self.status()))
            if self.meta is not None:
                q.put(_sse("meta", dict(episode_id=self.episode_id, meta=self.meta)))
                if self.rows:
                    q.put(_sse("rows", dict(episode_id=self.episode_id, t=self.t, rows=self.rows)))
                if self.summary is not None:
                    q.put(_sse("end", dict(episode_id=self.episode_id, summary=self.summary)))
            self.subs.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self.cond:
            if q in self.subs:
                self.subs.remove(q)

    # ------------------------------------------------------------------ StreamSink callbacks
    def episode_started(self, meta: dict) -> None:
        with self.cond:
            self.meta, self.rows, self.summary, self.t = meta, [], None, 0.0
            self._broadcast(_sse("meta", dict(episode_id=self.episode_id, meta=meta)))
            self._broadcast_status()

    def publish_rows(self, t: float, rows: list[list[Any]]) -> None:
        with self.cond:
            self.rows.extend(rows)
            self.t = t
            self._broadcast(_sse("rows", dict(episode_id=self.episode_id, t=t, rows=rows)))

    def episode_ended(self, summary: dict) -> None:
        with self.cond:
            self.summary = summary
            self._broadcast(_sse("end", dict(episode_id=self.episode_id, summary=summary)))

    # ------------------------------------------------------------------ pacing (sim thread)
    def on_step(self, t: float) -> None:
        """``run_episode`` callback: publish the step, then wait for pace/pause/restart."""
        self.stream.flush(t)
        with self.cond:
            self.t = t
            while True:
                if self._pending is not None or self._shutdown:
                    raise EpisodeStopped
                if self.paused:
                    self._anchor = None
                    self.cond.wait(WAIT_SLICE_S)
                    continue
                if self.speed is None:
                    return
                if self._anchor is None or self._anchor[2] != self.speed:
                    self._anchor = (time.monotonic(), t, self.speed)
                wait = self._anchor[0] + (t - self._anchor[1]) / self.speed - time.monotonic()
                if wait <= 0:
                    return
                self.cond.wait(min(wait, WAIT_SLICE_S))

    # ------------------------------------------------------------------ control (HTTP threads)
    def states(self) -> list[dict[str, Any]]:
        """Initial states that a learner can load."""
        return list_states(self.runs_root / "states")

    def _restart(self, cfg: ScenarioConfig, policy: PolicySpec, state: str | None) -> None:
        """Ask for a new episode, after checking that it can run: on ValueError the current one goes on."""
        check_policy(policy, cfg)
        if state is not None:
            if not isinstance(state, str) or state not in {x["name"] for x in self.states()}:  # a name of the list, never a path
                raise ValueError(f"unknown initial state {state!r}")
            if isinstance(policy, str):
                raise ValueError(f"policy {policy!r} has no state to load: it does not learn")
            load_state(self.runs_root / "states" / state, make_plan_policy(policy, cfg, SeedManager(cfg.seed)), cfg)
        self._pending = dict(cfg=cfg, policy=policy, state=state)

    def control(self, msg: dict) -> dict[str, Any]:
        """Apply ``{"action": ...}``; raises ValueError on a bad message."""
        act = msg.get("action")
        with self.cond:
            if act == "pause":
                self.paused = True
            elif act == "resume":
                self.paused = False
            elif act == "speed":
                v = msg.get("speed")
                if v == "max":
                    self.speed = None
                elif isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
                    self.speed = float(v)
                else:
                    raise ValueError("speed must be a number > 0 or 'max'")
                self._anchor = None
            elif act == "restart":
                seed = msg.get("seed", self.cfg.seed)
                policy = parse_policy(msg["policy"]) if "policy" in msg else self.policy
                if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
                    raise ValueError("seed must be a non-negative integer")
                self._restart(self.cfg.model_copy(update={"seed": seed}), policy, msg.get("load_state"))
            else:
                raise ValueError(f"unknown action {act!r}")
            self._broadcast_status()
            self.cond.notify_all()
        return self.status()

    def load_scenario(self, cfg: ScenarioConfig, policy: PolicySpec | None = None, state: str | None = None) -> dict[str, Any]:
        """Replace the scenario (already validated) and restart the episode with it.

        Without ``policy`` the current one stays; without ``state`` the learner starts from nothing.
        """
        with self.cond:
            self._restart(cfg, policy or self.policy, state)
            self.cond.notify_all()
        return dict(ok=True, scenario=cfg.name, seed=cfg.seed, satellites=cfg.n_satellites)

    # ------------------------------------------------------------------ episode loop
    def start(self) -> threading.Thread:
        self._thread = threading.Thread(target=self.run_forever, name="eosol-live-sim", daemon=True)
        self._thread.start()
        return self._thread

    def shutdown(self) -> None:
        with self.cond:
            self._shutdown = True
            self._broadcast("")  # wake SSE writers
            self.cond.notify_all()

    def wait_episode(self, episode_id: int, timeout: float = 60.0) -> bool:
        """Block until episode ``episode_id`` has ended (tests)."""
        deadline = time.monotonic() + timeout
        with self.cond:
            while not (self.episode_id == episode_id and self.done):
                left = deadline - time.monotonic()
                if left <= 0:
                    return False
                self.cond.wait(min(left, WAIT_SLICE_S))
        return True

    def run_forever(self) -> None:
        while True:
            with self.cond:
                if self._shutdown:
                    return
                if self._pending is not None:
                    self.cfg, self.policy, self.state = (self._pending[k] for k in ("cfg", "policy", "state"))
                    self._pending = None
                self.episode_id += 1
                stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
                self.run_dir = self.runs_root / "live" / f"{stamp}-e{self.episode_id}-{self.cfg.name}-s{self.cfg.seed}-{policy_label(self.policy)}"
                self.done, self.error, self._anchor = False, None, None
                cfg, policy, run_dir = self.cfg, self.policy, self.run_dir
                start = None if self.state is None else self.runs_root / "states" / self.state
            try:
                run_episode(cfg, MultiSink([LogSink(run_dir), self.stream]), policy=policy, on_step=self.on_step, references=self.runs_root / "reference", load_from=start)
            except Exception as e:  # keep the server alive; report the error to the viewer
                traceback.print_exc()
                with self.cond:
                    self.error = f"episode failed: {e}"
            with self.cond:
                self.done = True
                self._broadcast_status()
                self.cond.notify_all()
                while self._pending is None and not self._shutdown:
                    self.cond.wait(WAIT_SLICE_S)
