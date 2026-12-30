"""Round problem X_t(h_t) of the simulator, built from the task catalogue (R2)."""

from __future__ import annotations

from collections.abc import Collection

import numpy as np

from eosol.config.models import ScenarioConfig
from eosol.core.events import energy_fraction, priority_at
from eosol.core.outcomes import QualityModel
from eosol.core.plan import LastTask, Plan, RoundProblem
from eosol.core.platform import SatelliteParams
from eosol.core.tasks import Task, make_round_tasks
from eosol.sim.builder import BuiltScenario


class ProblemBuilder:
    """Same :class:`RoundProblem` as the abstract level, so that oracles and learners are shared.

    ℓ_j is the last planned task of the satellite, as in the abstract level: the satellite
    was pointing there even when the image failed.
    """

    def __init__(self, cfg: ScenarioConfig, built: BuiltScenario) -> None:
        self.satellites = tuple(SatelliteParams.from_config(o.name, cfg.satellite) for o in built.orbits)
        self.target_ids = [s.target_id for s in built.targets]
        self._sat = {s.name: j for j, s in enumerate(self.satellites)}
        self._target = {x: n for n, x in enumerate(self.target_ids)}
        self._cell = np.array([s.cell_id for s in built.targets], dtype=int)
        self._priority = np.array([s.priority for s in built.targets], dtype=float)
        self._n_classes = cfg.cells.n_classes
        self._quality = QualityModel(cfg.outcomes)
        self._memory = np.full(len(self.satellites), cfg.satellite.memory_budget)
        self._energy = np.full(len(self.satellites), cfg.satellite.energy_budget)
        self._change, self._n_rounds = cfg.nonstationarity if cfg.features.nonstationarity else None, cfg.horizon.n_rounds
        self._last: list[LastTask | None] = [None] * len(self.satellites)

    def priority_at(self, t: int) -> np.ndarray:
        """ρ of every target in round ``t``."""
        return priority_at(self._priority, self._cell, self._change, t)

    def energy_at(self, t: int) -> np.ndarray:
        """E^C of round ``t``, one per satellite."""
        return self._energy * energy_fraction(self._change, t, self._n_rounds)

    def build(self, t: int, tasks: Collection[Task]) -> RoundProblem:
        """Problem of round ``t`` on the executable tasks of the catalogue."""
        names = [s.name for s in self.satellites]
        p = make_round_tasks(
            names, self.target_ids, [self._sat[x.sat] for x in tasks], [self._target[x.target_id] for x in tasks],
            [x.start_s for x in tasks], [x.duration_s for x in tasks], [x.off_nadir_deg for x in tasks],
            [x.pointing for x in tasks],
        )
        priority = self.priority_at(t)[p.target]
        return RoundProblem(
            t=t, n_classes=self._n_classes, satellites=self.satellites, memory_budget=self._memory.copy(),
            energy_budget=self.energy_at(t), last=tuple(self._last), tasks=p, cell=self._cell[p.target], priority=priority,
            weight=self._quality.weight(priority, p.off_nadir_deg) if self._quality.cfg.quality_known else None,
        )

    def commit(self, problem: RoundProblem, plan: Plan) -> None:
        """Update ℓ_j after the plan of a round."""
        p = problem.tasks
        for j, path in enumerate(plan.paths):
            if path:
                n = problem.index[path[-1]]
                self._last[j] = LastTask(float(p.start_s[n] + p.duration_s[n]), p.pointing[n])
