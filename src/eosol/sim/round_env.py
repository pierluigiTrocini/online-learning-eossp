"""R1: decision rounds of fixed duration Π (one orbit) on top of the BSK-RL environment.

Round t = 1..T covers W_t = [(t−1)Π, tΠ). One :meth:`RoundEnv.step` is one round; inside it
BSK-RL advances with its own event-driven steps. Boundaries are absolute multiples of Π,
but the simulator only stops on its ticks (``sim_rate_s``): a round ends at most one tick
after tΠ and the difference does not accumulate.
"""

from __future__ import annotations

from typing import Any

from eosol.policies.demo import DemoPolicy
from eosol.sim.recorder import StepLoop, rounded
from eosol.sim.tasks import Task, TaskCatalog


class RoundEnv:
    """Single-agent environment whose step is one round.

    Until joint plans exist (R3) the action of a round is a demonstration policy, asked for
    an action whenever a satellite needs one. The round boundary does not interrupt tasks in
    progress: a task belongs to the round in which it starts.

    Args:
        loop: Inner loop on an environment that has already been reset.
        n_rounds: T, number of rounds of the episode.
        catalog: Task catalogue (R2, ``features.cells``), or ``None``.
    """

    def __init__(self, loop: StepLoop, n_rounds: int, catalog: TaskCatalog | None = None) -> None:
        self.loop, self.n_rounds = loop, n_rounds
        self.period_s = loop.built.round_period_s
        self.t = 0  # last completed (or interrupted) round
        self._over = True
        self.catalog = catalog
        self._tasks: list[Task] = []  # tasks of the next round

    def _resources(self) -> dict[str, dict[str, float]]:
        return {
            name: dict(battery=rounded(s.dynamics.battery_charge_fraction), storage=rounded(s.dynamics.storage_level_fraction))
            for name, s in self.loop.rec.sats.items()
        }

    def _obs(self) -> dict[str, Any]:
        """Observation of the next round: index, nominal bounds, satellite resources and tasks.

        D_t is empty until feedback exists (R4), so a target already imaged stays available.
        """
        t = self.t + 1
        self._tasks = [] if self.catalog is None or self._over else self.catalog.tasks_of_round(t)
        return dict(t=t, t0=(t - 1) * self.period_s, t1=t * self.period_s, satellites=self._resources(), tasks=self._tasks)

    def reset(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Log the initial state and return ``(obs, info)`` of round 1. Call it once."""
        if self.t or not self._over:
            raise RuntimeError("RoundEnv runs one episode: build a new one to restart")
        self.loop.begin()
        self._over = self.loop.stopped
        return self._obs(), dict(t=0, stopped=self.loop.stopped)

    def step(self, action_round: DemoPolicy) -> tuple[dict[str, Any], list[dict[str, Any]], bool, bool, dict[str, Any]]:
        """Run the next round.

        Returns:
            ``(obs, feedback, terminated, truncated, info)``: observation of the following
            round; feedback arrived in this round (always empty until R4); ``terminated``
            when a satellite is lost; ``truncated`` after round T or an early stop;
            ``info["t"]`` is the round just run.
        """
        if self._over:
            raise RuntimeError("the episode is over (or reset() was not called)")
        loop, rec = self.loop, self.loop.rec
        t = self.t + 1
        t1 = t * self.period_s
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
            ),
        )
        self.t = t
        terminated = loop.satellite_lost
        truncated = t >= self.n_rounds or loop.stopped
        self._over = terminated or truncated
        return self._obs(), [], terminated, truncated, dict(t=t, complete=complete, stopped=loop.stopped)
