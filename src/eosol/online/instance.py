"""Abstract instance: the contract between synthetic generator, BSK-RL bridge and experiments.

An instance holds geometry, requests and budgets of the H rounds. It holds neither θ nor the
outcomes. It does contain future arrivals and the seed, so a learner never receives it: it
only sees the :class:`~eosol.core.plan.RoundProblem` of the current round.

On disk: ``meta.json`` plus ``arrays.npz``. Task ids are not stored: they are a function of
satellite, target and start time.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import numpy as np

from eosol.config.models import NonStationarity, Slew
from eosol.core.events import energy_fraction, priority_at
from eosol.core.platform import SatelliteParams
from eosol.core.tasks import RoundTasks, make_round_tasks, task_id

INSTANCE_SCHEMA_VERSION = 1


class InvalidInstance(ValueError):
    """The instance breaks the format; ``errors`` lists every problem found."""

    def __init__(self, errors: list[str]) -> None:
        super().__init__("; ".join(errors))
        self.errors = errors


@dataclass(frozen=True)
class InstanceMeta:
    name: str
    source: str  # "synthetic" or "bsk_rl"
    seed: int
    n_rounds: int  # H
    period_s: float  # Π
    n_classes: int  # K
    delta_s: float  # δ (A1)
    frame: str  # frame of the pointing vectors: "local_flat" or "J2000"
    schema_version: int = INSTANCE_SCHEMA_VERSION


@dataclass(frozen=True)
class Targets:
    """Requests i = 0..I-1. ``deadline_s`` is infinite when the request never expires."""

    target_id: tuple[str, ...]
    cell: np.ndarray  # class c(i) (A6)
    priority: np.ndarray  # ρ_i
    arrival_s: np.ndarray  # a_i
    deadline_s: np.ndarray  # b_i

    def __len__(self) -> int:
        return len(self.target_id)


@dataclass(frozen=True)
class Instance:
    meta: InstanceMeta
    satellites: tuple[SatelliteParams, ...]
    memory_budget: np.ndarray  # M^C [images], shape (J, H)
    energy_budget: np.ndarray  # E^C [J], shape (J, H): exogenous and known
    targets: Targets
    rounds: tuple[RoundTasks, ...]
    priority_by_round: np.ndarray | None = None  # ρ_i,t, shape (H, I); None = constant

    def priority_at(self, t: int) -> np.ndarray:
        """ρ of every target in round ``t`` (1-based). Always read it here."""
        return self.targets.priority if self.priority_by_round is None else self.priority_by_round[t - 1]

    def validate(self) -> Instance:
        """Return self, or raise :class:`InvalidInstance` with the list of problems."""
        m, tg, err = self.meta, self.targets, []
        names, shape = [s.name for s in self.satellites], (len(self.satellites), m.n_rounds)
        if m.schema_version != INSTANCE_SCHEMA_VERSION:
            err.append(f"schema_version {m.schema_version}, expected {INSTANCE_SCHEMA_VERSION}")
        if len(self.rounds) != m.n_rounds:
            err.append(f"{len(self.rounds)} rounds, expected H = {m.n_rounds}")
        if len(set(names)) != len(names) or not names:
            err.append("satellite names must be unique and not empty")
        for label, b in (("memory_budget", self.memory_budget), ("energy_budget", self.energy_budget)):
            if b.shape != shape:
                err.append(f"{label} has shape {b.shape}, expected (J, H) = {shape}")
            elif not (np.isfinite(b).all() and (b >= 0).all()):
                err.append(f"{label} must be finite and non-negative")
        if any(len(x) != len(tg) for x in (tg.cell, tg.priority, tg.arrival_s, tg.deadline_s)):
            raise InvalidInstance([*err, "target arrays have different lengths"])
        if len(set(tg.target_id)) != len(tg):
            err.append("target ids are not unique")
        if not ((tg.cell >= 0) & (tg.cell < m.n_classes)).all():
            err.append(f"target cells must be in [0, K = {m.n_classes})")
        if not ((tg.priority >= 0) & (tg.priority <= 1)).all():
            err.append("priorities must be in [0, 1]")
        x = self.priority_by_round
        if x is not None and (x.shape != (m.n_rounds, len(tg)) or not ((x >= 0) & (x <= 1)).all()):
            err.append(f"priority_by_round must have shape (H, I) = {(m.n_rounds, len(tg))} and values in [0, 1]")
        if not (tg.deadline_s >= tg.arrival_s).all():
            err.append("a deadline comes before its arrival")
        seen: set[str] = set()
        for t, p in enumerate(self.rounds, start=1):
            err += [f"round {t}: {e}" for e in self._round_errors(t, p, names, seen)]
        if err:
            raise InvalidInstance(err)
        return self

    def _round_errors(self, t: int, p: RoundTasks, names: list[str], seen: set[str]) -> list[str]:
        if any(len(getattr(p, f.name)) != len(p) for f in fields(p)) or p.pointing.shape != (len(p), 3):
            return ["task arrays have different lengths"]
        if len(p) == 0:
            return []
        if not (((p.sat >= 0) & (p.sat < len(names))).all() and ((p.target >= 0) & (p.target < len(self.targets))).all()):
            return ["unknown satellite or target index"]
        err, tg = [], self.targets
        ids = p.task_id.tolist()
        rows = zip(p.sat.tolist(), p.target.tolist(), p.start_s.tolist())
        if ids != [task_id(names[j], tg.target_id[i], s) for j, i, s in rows]:
            err.append("task ids do not match satellite, target and start time")
        if len(set(ids)) != len(ids) or not seen.isdisjoint(ids):
            err.append("task ids are not unique")
        seen.update(ids)
        if not np.issubdtype(p.start_s.dtype, np.integer) or not (p.start_s // self.meta.period_s + 1 == t).all():
            err.append("start times must be whole seconds in [(t-1)Π, tΠ)")
        if not (p.duration_s > 0).all():
            err.append("durations must be positive")
        if not (p.start_s + p.duration_s <= tg.deadline_s[p.target]).all():
            err.append("a task ends after the deadline of its target")
        if not (np.abs(np.linalg.norm(p.pointing, axis=1) - 1) <= 1e-6).all():
            err.append("pointing vectors must have norm 1")
        if not ((p.off_nadir_deg >= 0) & (p.off_nadir_deg < 90)).all():
            err.append("off-nadir angles must be in [0, 90)")
        return err

    def save(self, folder: str | Path) -> None:
        """Write ``meta.json`` and ``arrays.npz`` into ``folder``."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        meta = dict(
            meta=asdict(self.meta),
            satellites=[{**vars(s), "slew": s.slew.model_dump()} for s in self.satellites],
            target_ids=list(self.targets.target_id),
        )
        (folder / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
        arrays = {f"targets.{f.name}": getattr(self.targets, f.name) for f in fields(Targets) if f.name != "target_id"}
        for f in fields(RoundTasks):
            if f.name != "task_id":
                arrays[f"tasks.{f.name}"] = np.concatenate([getattr(p, f.name) for p in self.rounds])
        if self.priority_by_round is not None:
            arrays["priority_by_round"] = self.priority_by_round
        np.savez_compressed(
            folder / "arrays.npz", memory_budget=self.memory_budget, energy_budget=self.energy_budget,
            tasks_per_round=np.array([len(p) for p in self.rounds]), **arrays,
        )

    @classmethod
    def load(cls, folder: str | Path) -> Instance:
        """Read and validate an instance written by :meth:`save`."""
        folder = Path(folder)
        raw = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        with np.load(folder / "arrays.npz", allow_pickle=False) as z:
            a = {k: z[k] for k in z.files}
        sats = tuple(SatelliteParams(**{**s, "slew": Slew(**s["slew"])}) for s in raw["satellites"])
        targets = Targets(tuple(raw["target_ids"]), *(a[f"targets.{f.name}"] for f in fields(Targets) if f.name != "target_id"))
        names, ends, rounds = [s.name for s in sats], np.cumsum(a["tasks_per_round"]), []
        for lo, hi in zip(np.r_[0, ends[:-1]], ends):
            cols = [a[f"tasks.{f.name}"][lo:hi] for f in fields(RoundTasks) if f.name != "task_id"]
            rounds.append(make_round_tasks(names, targets.target_id, *cols))
        return cls(InstanceMeta(**raw["meta"]), sats, a["memory_budget"], a["energy_budget"], targets, tuple(rounds), a.get("priority_by_round")).validate()


def with_changes(inst: Instance, change: NonStationarity | None) -> Instance:
    """Instance with the priority events and the loss of E^C of ``change`` (θ is not part of it)."""
    if change is None:
        return inst
    h, tg = inst.meta.n_rounds, inst.targets
    fraction = np.array([energy_fraction(change, t, h) for t in range(1, h + 1)])
    rho = np.stack([priority_at(tg.priority, tg.cell, change, t) for t in range(1, h + 1)]) if change.priority_events else None
    return replace(inst, energy_budget=inst.energy_budget * fraction, priority_by_round=rho).validate()


def same_instance(a: Instance, b: Instance) -> bool:
    """Equality of content (arrays compared element by element)."""
    if (a.meta, a.satellites, a.targets.target_id, len(a.rounds)) != (b.meta, b.satellites, b.targets.target_id, len(b.rounds)):
        return False
    if (a.priority_by_round is None) != (b.priority_by_round is None):
        return False
    pairs = [(a.memory_budget, b.memory_budget), (a.energy_budget, b.energy_budget)]
    pairs += [(a.priority_by_round, b.priority_by_round)] if a.priority_by_round is not None else []
    pairs += [(getattr(a.targets, f.name), getattr(b.targets, f.name)) for f in fields(Targets) if f.name != "target_id"]
    pairs += [(getattr(p, f.name), getattr(q, f.name)) for p, q in zip(a.rounds, b.rounds) for f in fields(RoundTasks)]
    return all(np.array_equal(x, y) for x, y in pairs)


#: Below this ratio the satellites photograph almost everything they see: nothing to learn.
MIN_COMPETITION = 3.0


def competition_ratio(inst: Instance) -> float:
    """Targets visible per round divided by the capacity in images, averaged over the rounds.

    Computed on the instance, so it does not depend on the learner: targets already served are
    counted as visible and the ratio along an episode is lower.
    """
    ratios = []
    for t, p in enumerate(inst.rounds, start=1):
        arrived = inst.targets.arrival_s[p.target] <= (t - 1) * inst.meta.period_s
        if len(p):
            d = float(np.median(p.duration_s))
            capacity = sum(np.floor(b / (d * s.memory_rate) + 1e-9) for b, s in zip(inst.memory_budget[:, t - 1], inst.satellites))
            ratios.append(len(np.unique(p.target[arrived])) / capacity if capacity else np.inf)
        else:
            ratios.append(0.0)
    return float(np.mean(ratios))
