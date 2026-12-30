"""Abstract instance: the contract between synthetic generator, BSK-RL bridge and experiments.

An instance holds geometry, requests and budgets of the H rounds. It holds neither θ nor the
outcomes. It does contain future arrivals and the seed, so a learner never receives it: it
only sees the :class:`~eosol.core.plan.RoundProblem` of the current round.

On disk: ``meta.json`` plus ``arrays.npz``. Task ids are not stored: they are a function of
satellite, target and start time.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

from eosol.config.models import Slew
from eosol.core.platform import SatelliteParams
from eosol.core.tasks import task_id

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
class RoundTasks:
    """Θ of one round before the availability filter (A4), one entry per task p."""

    task_id: np.ndarray  # built-in ``str`` objects: they are the keys of (A17)
    sat: np.ndarray  # index j
    target: np.ndarray  # index of i(p)
    start_s: np.ndarray  # t_p, whole seconds from the start of the episode
    duration_s: np.ndarray  # d_p
    off_nadir_deg: np.ndarray  # φ_p
    pointing: np.ndarray  # (n, 3) unit vectors

    def __len__(self) -> int:
        return len(self.sat)

    def take(self, index: np.ndarray) -> RoundTasks:
        """Subset of the tasks (boolean mask or integer indices)."""
        return RoundTasks(*(getattr(self, f.name)[index] for f in fields(self)))


def make_round_tasks(sat_names, target_ids, sat, target, start_s, duration_s, off_nadir_deg, pointing) -> RoundTasks:
    """Build the tasks of a round from indices and geometry; the ids are derived."""
    sat, target, start_s = (np.asarray(x, dtype=np.int64).reshape(-1) for x in (sat, target, start_s))
    ids = np.empty(len(sat), dtype=object)
    ids[:] = [task_id(sat_names[j], target_ids[i], s) for j, i, s in zip(sat.tolist(), target.tolist(), start_s.tolist())]
    return RoundTasks(
        ids, sat, target, start_s, np.asarray(duration_s, dtype=float).reshape(-1),
        np.asarray(off_nadir_deg, dtype=float).reshape(-1), np.asarray(pointing, dtype=float).reshape(-1, 3),
    )


@dataclass(frozen=True)
class Instance:
    meta: InstanceMeta
    satellites: tuple[SatelliteParams, ...]
    memory_budget: np.ndarray  # M^C [images], shape (J, H)
    energy_budget: np.ndarray  # E^C [J], shape (J, H): exogenous and known
    targets: Targets
    rounds: tuple[RoundTasks, ...]

    def priority_at(self, t: int) -> np.ndarray:
        """ρ of every target in round ``t`` (1-based). Constant for now; always read it here."""
        return self.targets.priority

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
        return cls(InstanceMeta(**raw["meta"]), sats, a["memory_budget"], a["energy_budget"], targets, tuple(rounds)).validate()


def same_instance(a: Instance, b: Instance) -> bool:
    """Equality of content (arrays compared element by element)."""
    if (a.meta, a.satellites, a.targets.target_id, len(a.rounds)) != (b.meta, b.satellites, b.targets.target_id, len(b.rounds)):
        return False
    pairs = [(a.memory_budget, b.memory_budget), (a.energy_budget, b.energy_budget)]
    pairs += [(getattr(a.targets, f.name), getattr(b.targets, f.name)) for f in fields(Targets) if f.name != "target_id"]
    pairs += [(getattr(p, f.name), getattr(q, f.name)) for p, q in zip(a.rounds, b.rounds) for f in fields(RoundTasks)]
    return all(np.array_equal(x, y) for x, y in pairs)
