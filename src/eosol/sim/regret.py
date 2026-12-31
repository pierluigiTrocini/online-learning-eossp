"""Regret of an episode of the simulator, and the episode of π* it is compared with.

Both regrets use the means μ_p of the *planned* tasks: they measure the choices. A planned task
that was not executed is a physical divergence, counted apart.

The trajectory regret needs π* on the same scenario and seed. Its episode does not depend on the
learner, so it runs once and its means are kept in a file, whose name depends on everything that
could change them. Without the file the trajectory regret is unknown and the episode goes on.
"""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path
from typing import Any

import numpy as np

from eosol.config.models import OracleSpec, ScenarioConfig
from eosol.core.evaluation import comparison_plan, plan_mean_reward, true_means
from eosol.core.learners import KnownTheta
from eosol.core.outcomes import OutcomeModel
from eosol.core.plan import Plan, RoundProblem
from eosol.policies.plans import LearnerPolicy
from eosol.provenance import package_versions, source_fingerprint
from eosol.seeding import STREAMS, SeedManager


class RegretMeter:
    """Judges every plan. It knows the policy and the true model; the policy does not know it.

    Args:
        outcomes: True outcome model.
        policy: Policy of the episode.
        target_ids: Every target, in the order of the indices of the problems.
        reference: Σ μ_p of π* by round, or ``None``.
    """

    def __init__(self, outcomes: OutcomeModel, policy: LearnerPolicy, target_ids: list[str], reference: dict[int, float] | None = None) -> None:
        self._outcomes, self._policy, self._targets = outcomes, policy, target_ids
        self.reference = reference
        self.rows: list[dict[str, Any]] = []  # one per round; the regrets are those of the round, not cumulated
        self._means: dict[str, float] = {}  # μ of the planned tasks of the controlled rounds
        self.n_lost, self.lost = 0, 0.0

    def planned(self, problem: RoundProblem, plan: Plan, controlled: bool, served: set[str]) -> dict[str, Any]:
        """Judge the plan of a round before it is executed. ``served`` is D*_t."""
        mu, mask = true_means(self._outcomes, problem), np.array([x in served for x in self._targets], dtype=bool)
        value = plan_mean_reward(mu, problem, plan, mask)
        best, ratio, reference = None, None, None if self.reference is None else self.reference[problem.t]
        if controlled:
            last = self._policy.last
            best = plan_mean_reward(mu, problem, comparison_plan(mu, problem, self._policy.oracle, last.scores, plan), mask)
            ratio = last.solution.certified_ratio
            self._means.update((x, float(mu[problem.index[x]])) for x in plan.task_ids)
        if isinstance(self._policy.learner, KnownTheta):  # it is its own reference
            reference = value
        row = dict(
            t=problem.t, controlled=controlled, value=value, comparison=best, per_round_regret=0.0 if best is None else best - value,
            trajectory_regret=0.0 if not controlled else None if reference is None else reference - value, certified_ratio=ratio,
        )
        self.rows.append(row)
        return row

    def not_executed(self, task_id: str) -> None:
        if task_id in self._means:
            self.n_lost += 1
            self.lost += self._means[task_id]

    def summary(self) -> dict[str, Any]:
        """Totals over the controlled rounds."""
        mine = [r for r in self.rows if r["controlled"]]
        total = lambda k: round(float(sum(r[k] for r in mine)), 6) if all(r[k] is not None for r in mine) else None  # noqa: E731
        ratios = [r["certified_ratio"] for r in mine]
        return dict(
            mean_reward=total("value"), per_round_regret=total("per_round_regret"), trajectory_regret=total("trajectory_regret"),
            certified_ratio=dict(mean=round(float(np.mean(ratios)), 6), min=round(min(ratios), 6)) if ratios else None,
            not_executed=dict(n=self.n_lost, mean_reward=round(self.lost, 6)),
        )


def _identity(cfg: ScenarioConfig, seeds: SeedManager, oracle: OracleSpec) -> dict[str, Any]:
    """Everything that could change the episode of π*. Logs are not identical across platforms."""
    return dict(
        scenario=cfg.model_dump(mode="json", exclude={"viz"}), streams={s: seeds.stream_seed(s) for s in STREAMS if s != "policy"},
        oracle=oracle.model_dump(mode="json"), source=source_fingerprint(), versions=package_versions("bsk", "bsk-rl", "numpy", "scipy"),
        platform=f"{platform.system()} {platform.machine()}",
    )


def _path(folder: str | Path, cfg: ScenarioConfig, identity: dict[str, Any]) -> Path:
    digest = hashlib.blake2b(json.dumps(identity, sort_keys=True).encode(), digest_size=8).hexdigest()
    return Path(folder) / f"{cfg.name}-s{cfg.seed}-{digest}.json"


def load_reference(folder: str | Path, cfg: ScenarioConfig, seeds: SeedManager, oracle: OracleSpec) -> dict[int, float] | None:
    """Σ μ_p of π* by round, or ``None`` when π* has not run on exactly this episode."""
    identity = _identity(cfg, seeds, oracle)
    path = _path(folder, cfg, identity)
    if not path.exists():
        return None
    content = json.loads(path.read_text(encoding="utf-8"))
    values = {r["t"]: r["value"] for r in content["rounds"]}
    return values if content["identity"] == identity and sorted(values) == list(range(1, cfg.horizon.n_rounds + 1)) else None


def save_reference(folder: str | Path, cfg: ScenarioConfig, seeds: SeedManager, oracle: OracleSpec, meter: RegretMeter) -> Path:
    """Keep the rounds of a complete episode of π*."""
    identity = _identity(cfg, seeds, oracle)
    path = _path(folder, cfg, identity)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_suffix(".tmp")
    new.write_text(json.dumps(dict(identity=identity, rounds=[{k: r[k] for k in ("t", "controlled", "value")} for r in meter.rows]), indent=1), encoding="utf-8")
    new.replace(path)  # never a file written by half
    return path
