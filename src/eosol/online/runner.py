"""Experiment: seeds × learners, tables on disk.

For every seed: one instance, one θ and one stream of outcomes. Each learner has its own
environment, history and random generator, so adding a learner does not change the others.
"""

from __future__ import annotations

import csv
import json
import multiprocessing
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import yaml

from eosol.core.emergency import EmergencyChannel
from eosol.core.evaluation import comparison_plan, true_means
from eosol.core.learners import KnownTheta, Learner, make_learner
from eosol.core.milp import MilpOracle, make_oracle
from eosol.core.oracles import Oracle, QuickBound, dp_upper_bound, plan_value
from eosol.core.outcomes import OutcomeModel
from eosol.core.plan import Plan, RoundProblem
from eosol.core.theta import VaryingTheta, make_theta
from eosol.online.cache import SeedCache, SeedResult
from eosol.online.clairvoyant import clairvoyant
from eosol.online.config import OnlineConfig, StoredInstances
from eosol.online.env import OnlineEnv, RoundResult, TaskDelay
from eosol.online.instance import MIN_COMPETITION, Instance, competition_ratio, with_changes
from eosol.online.regret import COLUMNS, EXACT_REFERENCE, REFERENCE, alpha_regret, mean_and_stderr, reference_label, regret_rows, summarize
from eosol.online.synthetic import generate_instance
from eosol.provenance import git_commit, git_dirty, package_versions
from eosol.seeding import SeedManager

ALPHA = "α is the smallest ratio observed on the sampled rounds solved to proven optimality, along π*: an empirical estimate, not a guarantee."


def notes(cfg: OnlineConfig, alpha_known: bool) -> list[str]:
    """How to read the results of ``cfg``."""
    kind = cfg.oracle.kind
    out = [
        f"Regret is measured against π* = '{reference_label(kind)}'. π* is myopic and uses the same {kind} oracle: it is not an upper bound and the regret may be negative.",
        "The per-round regret compares each plan with the one of the same oracle on the same problem and the true mean rewards: "
        + ("with the greedy oracle it may be negative." if kind == "greedy" else "it can only be negative in rounds not solved to optimality."),
        "Conclusions hold for the abstract model, not for a real satellite.",
    ]
    if kind == "greedy" and not alpha_known:
        out.append("The approximation ratio α of the greedy oracle has not been estimated: these values are not an α-regret (A24).")
    if cfg.outcomes.cloud_correlation:
        out.append(f"Clouds are correlated within a class and a round (ρ = {cfg.outcomes.cloud_correlation:g}). Regret and π* use θ, not the weather of the round, which nobody knows in advance.")
    fixed = [x.label for x in cfg.learners if x.kind in ("ucb", "thompson") and x.window is None]
    if fixed and cfg.nonstationarity is not None and cfg.nonstationarity.theta != "stationary":
        out.append(f"θ changes during the episode, but these learners have no window and assume it constant: {', '.join(fixed)}.")
    return out


def run_episode(
    instance: Instance, outcomes: OutcomeModel, learner: Learner, oracle: Oracle, timing: Counter | None = None,
    delay: Callable[[str], int] | None = None, emergency: EmergencyChannel | None = None,
    on_plan: Callable[[RoundProblem, Plan, bool], None] | None = None, allow_in_flight: bool = False,
    benchmark: Oracle | None = None,
) -> list[RoundResult]:
    """One episode of ``learner``: the protocol of §6.1, one result per round.

    Args:
        instance: Instance of the seed.
        outcomes: True outcome model.
        learner: Fresh learner.
        oracle: Oracle common to every learner.
        timing: Counter of the time [s] spent by learner, oracle and environment.
        delay: δ_p of a task, in rounds; none = 0.
        emergency: Channel that imposes the plan of the rounds in E. The learner is not asked.
        on_plan: Called with the problem, the plan and whether the learner decided it.
        allow_in_flight: Keep the targets with an outcome in flight available.
        benchmark: Oracle of x*, the plan for the true μ_p on the problem seen by the learner. It
            gives the regret per round, 0 in the rounds of E; none = not computed. When it is also
            ``oracle`` and the scores are the true μ_p, x* is the plan itself: π* has regret 0
            even if a time limit makes two solutions of the same problem differ.
    """
    env, results, timing = OnlineEnv(instance, outcomes, delay, allow_in_flight), [], Counter() if timing is None else timing
    for t in range(1, instance.meta.n_rounds + 1):
        c0 = time.perf_counter()
        feedback = env.deliver(t)
        c1 = time.perf_counter()
        learner.update(feedback)
        c2 = time.perf_counter()
        problem = env.problem(t)
        c3 = time.perf_counter()
        controlled = emergency is None or emergency.controls(t)
        scores = learner.select(problem) if controlled else None
        c4 = time.perf_counter()
        solution = oracle.solve_full(scores, problem) if controlled else None
        plan = solution.plan if controlled else emergency.plan(problem)[0]
        c5 = time.perf_counter()
        if on_plan is not None:
            on_plan(problem, plan, controlled)
        best = None
        if benchmark is not None and controlled:
            mine = (scores, plan) if benchmark is oracle else ()
            best = env.mean_reward(comparison_plan(true_means(outcomes, problem), problem, benchmark, *mine))
        c6 = time.perf_counter()
        result = replace(env.execute(plan, controlled), certified_ratio=solution.certified_ratio if controlled else None)
        if benchmark is not None:
            result = replace(result, per_round_regret=0.0 if best is None else best - result.mean_reward)
        results.append(result)
        c7 = time.perf_counter()
        timing.update(learner=c2 - c1 + c4 - c3, oracle=c5 - c4, benchmark=c6 - c5, environment=c1 - c0 + c3 - c2 + c7 - c6)
    return results


class AlphaSample(QuickBound):
    """Oracle of π* that also solves some rounds exactly, to estimate α. The plans stay greedy.

    Args:
        oracle: Oracle whose plans are returned.
        exact: Exact oracle.
        rounds: Rounds to sample.
    """

    def __init__(self, oracle: Oracle, exact: MilpOracle, rounds: set[int]) -> None:
        self.name, self._oracle, self._exact, self._rounds, self.samples = oracle.name, oracle, exact, rounds, []

    def solve(self, scores: np.ndarray, problem: RoundProblem) -> Plan:
        plan = self._oracle.solve(scores, problem)
        if problem.t in self._rounds:
            res, value, dp = self._exact.solve_full(scores, problem), plan_value(scores, problem, plan), dp_upper_bound(scores, problem)[0]
            bound = min(res.bound, dp)  # a solver stopped early may have a bound worse than the DP
            ratio = value / bound if bound > 0 else 1.0  # when not proven optimal: a lower bound on the true ratio
            self.samples.append(dict(t=problem.t, greedy=round(value, 6), exact=round(res.value, 6), bound=round(bound, 6), dp=round(dp, 6), ratio=round(ratio, 6), optimal=res.optimal))
        return plan


@dataclass
class Results:
    """Rows of every seed and learner, plus one record per seed."""

    config: OnlineConfig
    seeds: list[int]
    rows: list[dict]
    per_seed: list[dict]
    timing: Counter  # [s], summed over all seeds, also when they ran at the same time
    processes: int = 1
    n_reused: int = 0  # seeds read from the cache
    wall_s: float = 0.0  # real duration, without the seeds read from the cache

    def exact_summary(self) -> dict | None:
        """Estimate of α, α-regret and regret against V*_H; None when nothing was solved exactly."""
        out = self._alpha_summary() | self._clairvoyant_summary()
        return out or None

    def _clairvoyant_summary(self) -> dict:
        if not self.config.exact.clairvoyant:
            return {}
        best = np.array([s["clairvoyant"]["bound"] for s in self.per_seed])
        stats = {}
        for name in dict.fromkeys(r["learner"] for r in self.rows):
            gained = [sum(r["reward"] for r in self.rows if r["learner"] == name and r["seed"] == s and r["controlled"]) for s in self.seeds]
            mean, err = mean_and_stderr(best - np.array(gained))
            stats[name] = dict(mean=round(float(mean), 6), stderr=None if err is None else round(float(err), 6))
        return dict(clairvoyant_regret=stats, clairvoyant_not_proven=sum(not s["clairvoyant"]["optimal"] for s in self.per_seed))

    def _alpha_summary(self) -> dict:
        samples = [x for s in self.per_seed for x in s.get("alpha", [])]
        if not samples:
            return {}
        proven = [x for x in samples if x["optimal"]]
        other = [x["ratio"] for x in samples if not x["optimal"]]
        ratios = [x["ratio"] for x in proven]
        alpha = min(ratios, default=None)
        out = dict(alpha=dict(min=alpha, mean=round(float(np.mean(ratios)), 6) if ratios else None, n_rounds=len(ratios), n_not_proven=len(other), lower_bound_not_proven=min(other, default=None)), note=ALPHA)
        if alpha is None:
            return out
        out["dp_over_exact"] = round(sum(x["dp"] for x in proven) / max(sum(x["exact"] for x in proven), 1e-12), 4)  # how loose the DP bound is
        if self.config.exact.reference:
            names = dict.fromkeys(r["learner"] for r in self.rows if r["learner"] != EXACT_REFERENCE)
            stats = {n: mean_and_stderr(alpha_regret(self.rows, n, alpha)) for n in names}
            out["alpha_regret"] = {n: dict(mean=round(float(m), 6), stderr=None if e is None else round(float(e), 6)) for n, (m, e) in stats.items()}
            out["reference_not_proven"] = sum(s["exact_not_proven"] for s in self.per_seed)
        return out

    def optimality(self) -> dict | None:
        """Problems solved by the MILP oracle, and those not proven optimal in time; None with the greedy."""
        counts = [s["oracle"] for s in self.per_seed if "oracle" in s]
        return {k: sum(x[k] for x in counts) for k in counts[0]} if counts else None

    def summary(self) -> dict:
        exact, optimality = self.exact_summary(), self.optimality()
        ratio = float(np.mean([s["competition_ratio"] for s in self.per_seed]))
        n_learners = len(self.config.learners) + (not self.config.exact.alpha_rounds)  # π* is timed only without exact rounds
        episodes = len(self.seeds) * self.config.instance.n_rounds
        return dict(
            name=self.config.name, n_seeds=len(self.seeds), seeds=self.seeds, n_rounds=self.config.instance.n_rounds,
            reference=dict(learner=REFERENCE, label=reference_label(self.config.oracle.kind)),
            learners=summarize(self.rows),
            competition_ratio=dict(
                instance=round(ratio, 3), along_reference=round(float(np.mean([s["competition_along_reference"] for s in self.per_seed])), 3),
                warning=f"below {MIN_COMPETITION:g}: almost everything visible is photographed, there is little to learn" if ratio < MIN_COMPETITION else None,
            ),
            timing=dict(
                generation_ms_per_round=round(1e3 * self.timing["generation"] / episodes, 3),
                **{f"{k}_ms_per_round_and_learner": round(1e3 * self.timing[k] / episodes / n_learners, 3) for k in ("environment", "learner", "oracle", "benchmark")},
                total_s=round(sum(self.timing.values()), 2), wall_s=round(self.wall_s, 2), processes=self.processes, seeds_reused=self.n_reused,
            ),
            exact=exact, **(dict(optimality=optimality) if optimality else {}),
            notes=notes(self.config, bool(exact and "alpha" in exact)),
        )


def make_instance(cfg: OnlineConfig, seeds: SeedManager) -> Instance:
    """Instance of the seed, generated or read from disk, with the known changes of the config."""
    src = cfg.instance
    if isinstance(src, StoredInstances):
        inst = Instance.load(src.folder / f"seed{seeds.master_seed:03d}")
        m = inst.meta
        if (m.seed, m.n_rounds, m.n_classes) != (seeds.master_seed, src.n_rounds, src.n_classes):
            raise ValueError(f"stored instance has seed, H, K = {(m.seed, m.n_rounds, m.n_classes)}, the config says {(seeds.master_seed, src.n_rounds, src.n_classes)}")
    else:
        inst = generate_instance(src, seeds, cfg.name)
    return with_changes(inst, cfg.nonstationarity)


@dataclass
class World:
    """Everything that depends on the seed and not on the learner."""

    instance: Instance
    outcomes: OutcomeModel
    emergency: EmergencyChannel | None
    delay: TaskDelay


def make_world(cfg: OnlineConfig, seeds: SeedManager) -> World:
    """Instance, θ, outcomes, emergency rounds and delays of a seed."""
    inst = make_instance(cfg, seeds)
    h = inst.meta.n_rounds
    model = OutcomeModel(cfg.outcomes, seeds, make_theta(cfg.outcomes, cfg.nonstationarity, seeds, inst.meta.n_classes, h))
    return World(inst, model, EmergencyChannel(cfg.emergency, seeds, h) if cfg.emergency is not None else None, TaskDelay(seeds, cfg.max_delay_rounds))


def replay_learner(cfg: OnlineConfig, seed: int, label: str, on_plan: Callable[[RoundProblem, Plan, bool], None]) -> tuple[World, list[RoundResult]]:
    """One episode of learner ``label`` (or π*) as in :func:`run_seed`, showing its plans to ``on_plan``."""
    seeds = SeedManager(seed)
    w = make_world(cfg, seeds)
    learner = KnownTheta(w.outcomes) if label == REFERENCE else make_learner(cfg.learner(label), cfg.outcomes, w.instance.meta.n_classes, seeds)
    return w, run_episode(w.instance, w.outcomes, learner, make_oracle(cfg.oracle), delay=w.delay, emergency=w.emergency, on_plan=on_plan, allow_in_flight=cfg.allow_in_flight)


def run_seed(cfg: OnlineConfig, seed: int, timing: Counter, instance_dir: Path | None = None) -> tuple[list[dict], dict]:
    """π* and every learner of the config on the realization ``seed``."""
    seeds, c0 = SeedManager(seed), time.perf_counter()
    world = make_world(cfg, seeds)
    inst, model, theta, channel = world.instance, world.outcomes, world.outcomes.theta, world.emergency
    timing["generation"] += time.perf_counter() - c0
    if instance_dir is not None:
        inst.save(instance_dir / f"seed{seed:03d}")
    k, oracle = inst.meta.n_classes, make_oracle(cfg.oracle)
    common = dict(timing=timing, delay=world.delay, emergency=channel, allow_in_flight=cfg.allow_in_flight)
    common["benchmark"] = oracle if cfg.per_round_regret else None  # not the sampler of α, which records every call
    h, n_sampled = inst.meta.n_rounds, cfg.exact.alpha_rounds
    sampler = AlphaSample(oracle, MilpOracle(cfg.exact.time_limit_s), {int(x) for x in np.linspace(1, h, n_sampled + 2)[1:-1].round()} if n_sampled < h else set(range(1, h + 1)))
    # the exact solutions are not part of the time of the oracle
    reference = run_episode(inst, model, KnownTheta(model), sampler if n_sampled else oracle, **({**common, "timing": Counter()} if n_sampled else common))
    rows = regret_rows(seed, REFERENCE, reference, reference)
    for spec in cfg.learners:
        rows += regret_rows(seed, spec.label, run_episode(inst, model, make_learner(spec, cfg.outcomes, k, seeds), oracle, **common), reference)
    if cfg.exact.reference:
        exact = MilpOracle(cfg.exact.time_limit_s)
        rows += regret_rows(seed, EXACT_REFERENCE, run_episode(inst, model, KnownTheta(model), exact, **{**common, "timing": Counter()}), reference)
    ratio = competition_ratio(inst)
    visible = [len(np.unique(p.target)) for p in inst.rounds]
    capacity = np.mean(visible) / ratio if ratio else np.inf  # images per round
    info = dict(
        seed=seed, theta=[round(float(x), 6) for x in theta.theta(1)], n_targets=len(inst.targets), n_tasks=sum(len(p) for p in inst.rounds),
        competition_ratio=round(ratio, 4), competition_along_reference=round(float(np.mean([r.n_visible for r in reference]) / capacity), 4),
    )
    if n_sampled:
        info["alpha"] = sampler.samples
    if cfg.exact.reference:
        info["exact_not_proven"] = exact.n_unproven
    if isinstance(oracle, MilpOracle):
        decided = [r for r in rows if r["controlled"] and r["learner"] != EXACT_REFERENCE]
        unproven = sum(r["certified_ratio"] < 1 for r in decided)
        # the other problems are those of x*; for π* it is the plan itself and nothing is solved again
        info["oracle"] = dict(
            plans=len(decided), plans_not_proven=unproven,
            comparisons=oracle.n_solved - len(decided), comparisons_not_proven=oracle.n_unproven - unproven,
        )
    if cfg.exact.clairvoyant:
        best = clairvoyant(inst, model, channel.rounds if channel is not None else frozenset(), cfg.exact.time_limit_s)
        info["clairvoyant"] = dict(value=round(best.value, 6), bound=round(best.bound, 6), optimal=best.optimal)
    if channel is not None:
        info["emergency_rounds"] = sorted(channel.rounds)
    if isinstance(theta, VaryingTheta):  # ``theta`` is θ_1; the path is a function of config and seed
        info["theta_variation"] = round(theta.variation, 6)
        info["theta_changes"] = [t + 2 for t in np.flatnonzero(np.abs(np.diff(theta.path, axis=0)).max(axis=1)).tolist()] if cfg.nonstationarity.theta == "piecewise" else None
    return rows, info


def _complete_seed(cfg: OnlineConfig, seed: int, instance_dir: Path | None, cache: SeedCache | None) -> SeedResult:
    """Run one seed and save it. It is the job of a worker process."""
    timing: Counter = Counter()
    rows, info = run_seed(cfg, seed, timing, instance_dir)
    if cache is not None:
        cache.save(seed, (rows, info, timing))
    return rows, info, timing


def run_experiment(
    cfg: OnlineConfig, seeds: Sequence[int], instance_dir: Path | None = None, progress: Callable[[int], None] | None = None,
    processes: int = 1, cache: SeedCache | None = None,
) -> Results:
    """Run every seed. The results do not depend on ``processes``.

    Args:
        cfg: Experiment.
        seeds: Seeds, in the order of the tables.
        instance_dir: Also write the instances here.
        progress: Called with each seed as soon as it is computed, in any order.
        processes: Worker processes, one seed at a time each.
        cache: Completed seeds, read and written; none = compute all of them. If a seed fails
            the error is raised at once, and the seeds already completed stay in the cache.
    """
    c0, done, todo = time.perf_counter(), {}, []
    for seed in seeds:
        found = cache.load(seed) if cache is not None and (instance_dir is None or (instance_dir / f"seed{seed:03d}").exists()) else None
        if found is None:
            todo.append(seed)
        else:
            done[seed] = found
    n_reused = len(done)

    def finished(seed: int, result: SeedResult) -> None:
        done[seed] = result
        if progress is not None:
            progress(seed)

    if processes > 1 and len(todo) > 1:
        # "spawn" on every platform: a worker starts clean and inherits no state
        pool = ProcessPoolExecutor(min(processes, len(todo)), mp_context=multiprocessing.get_context("spawn"))
        try:
            jobs = {pool.submit(_complete_seed, cfg, seed, instance_dir, cache): seed for seed in todo}
            for job in as_completed(jobs):
                finished(jobs[job], job.result())
        finally:
            pool.shutdown(cancel_futures=True)  # after an error: the running seeds end, the others do not start
    else:
        for seed in todo:
            finished(seed, _complete_seed(cfg, seed, instance_dir, cache))
    parts = [done[seed] for seed in seeds]
    timing = sum((Counter(x) for _, _, x in parts), Counter())
    return Results(cfg, list(seeds), [r for rows, _, _ in parts for r in rows], [info for _, info, _ in parts], timing, processes, n_reused, time.perf_counter() - c0)


def _cell(x) -> str:
    return "" if x is None else str(int(x)) if isinstance(x, (bool, np.bool_)) else f"{x:.9g}" if isinstance(x, float) else str(x)


def write_results(res: Results, folder: str | Path) -> dict:
    """Write ``config.yaml``, ``meta.json``, ``rounds.csv``, ``seeds.json`` and ``summary.json``.

    ``rounds.csv`` and ``seeds.json`` depend only on config and seeds; times are in the summary.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.yaml").write_text(yaml.safe_dump(res.config.model_dump(mode="json"), sort_keys=False), encoding="utf-8")
    meta = dict(git_commit=git_commit(), git_dirty=git_dirty(), versions=package_versions("numpy", "scipy", "matplotlib", "eosol"), seeds=res.seeds)
    (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    with (folder / "rounds.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        w.writerows([_cell(r[c]) for c in COLUMNS] for r in res.rows)
    (folder / "seeds.json").write_text(json.dumps(res.per_seed, indent=1), encoding="utf-8")
    summary = res.summary()
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
