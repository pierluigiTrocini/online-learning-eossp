"""Tables of finished experiments, read from the folders written by ``run_online.py``.

Learners are compared seed by seed: on one seed they see the same instance, θ and clouds, so the
difference is much less noisy than the two means.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from eosol.online.config import OnlineConfig, load_online_config
from eosol.online.regret import REFERENCE, cumulative, mean_and_stderr

#: Column -> is a larger value better?
METRICS = dict(reward=True, pseudo_regret=False, per_round_regret=False)


@dataclass(frozen=True)
class Run:
    """Totals of one experiment at the end of the episode."""

    folder: Path
    config: OnlineConfig
    seeds: tuple[int, ...]
    totals: dict[str, dict[str, np.ndarray]]  # metric -> learner -> one value per seed
    optimality: dict | None  # counts of the problems solved by the MILP oracle

    @property
    def learners(self) -> list[str]:
        return list(self.totals["reward"])


def load_run(folder: str | Path) -> Run:
    """Read a folder. Every learner must have every round of every seed."""
    folder = Path(folder)
    cfg = load_online_config(folder / "config.yaml")
    with (folder / "rounds.csv").open(encoding="utf-8") as f:
        rows = [{"seed": int(r["seed"]), "learner": r["learner"], "t": int(r["t"]), **{m: float(r[m]) for m in METRICS}} for r in csv.DictReader(f)]
    seeds, learners = sorted({r["seed"] for r in rows}), [REFERENCE, *(x.label for x in cfg.learners)]
    expected = {(s, n, t) for s in seeds for n in learners for t in range(1, cfg.instance.n_rounds + 1)}
    if len(rows) != len(expected) or {(r["seed"], r["learner"], r["t"]) for r in rows} != expected:
        raise ValueError(f"{folder}: rounds.csv does not have every round of every learner and seed")
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    return Run(folder, cfg, tuple(seeds), {m: {n: cumulative(rows, n, m)[:, -1] for n in learners} for m in METRICS}, summary.get("optimality"))


def _statistics(x: np.ndarray) -> dict:
    mean, err = mean_and_stderr(x)
    return dict(mean=float(mean), stderr=None if err is None else float(err))


def compare(run: Run, metric: str, learner: str, other: str) -> dict:
    """``learner`` minus ``other``, seed by seed: mean, standard error and seeds where ``learner`` is better."""
    d = run.totals[metric][learner] - run.totals[metric][other]
    return dict(**_statistics(d), better=int((d > 0 if METRICS[metric] else d < 0).sum()), n_seeds=len(d))


def ranking(run: Run, metric: str = "pseudo_regret") -> list[str]:
    """Learners from best to worst by the mean; π* is left out."""
    sign = -1 if METRICS[metric] else 1
    return sorted((n for n in run.learners if n != REFERENCE), key=lambda n: sign * run.totals[metric][n].mean())


def check_same_experiment(a: Run, b: Run) -> None:
    """Raise unless the two runs differ only in the oracle and the name."""
    if a.seeds != b.seeds:
        raise ValueError(f"{a.folder} and {b.folder} have different seeds")
    if a.config.model_copy(update=dict(name="", oracle=b.config.oracle, n_seeds=1, first_seed=0)) != b.config.model_copy(update=dict(name="", n_seeds=1, first_seed=0)):
        raise ValueError(f"{a.folder} and {b.folder} differ in more than the oracle")


def swaps(a: Run, b: Run, metric: str = "pseudo_regret") -> list[dict]:
    """Pairs of learners in a different order in the two runs, with their paired difference in each."""
    check_same_experiment(a, b)
    first, second = ranking(a, metric), ranking(b, metric)
    return [
        dict(pair=(x, y), a=compare(a, metric, x, y), b=compare(b, metric, x, y))
        for x, y in combinations(first, 2) if second.index(x) > second.index(y)
    ]


def summary_table(runs: Sequence[Run]) -> list[dict]:
    """One row per run and learner."""
    return [
        dict(
            run=r.config.name, oracle=r.config.oracle.kind, cloud_correlation=r.config.outcomes.cloud_correlation, max_delay_rounds=r.config.max_delay_rounds,
            learner=n, n_seeds=len(r.seeds), **{f"{m}_{k}": v for m in METRICS for k, v in _statistics(r.totals[m][n]).items()},
        )
        for r in runs for n in r.learners
    ]


def paired_table(runs: Sequence[Run], base: str) -> list[dict]:
    """Every learner minus ``base``, one row per run, learner and metric."""
    return [
        dict(run=r.config.name, oracle=r.config.oracle.kind, learner=n, minus=base, metric=m, **compare(r, m, n, base))
        for r in runs for n in r.learners if n not in (base, REFERENCE) for m in METRICS
    ]


def _pm(x: dict, sign: bool = False) -> str:
    return f"{x['mean']:{'+' if sign else ''}.1f}" + ("" if x["stderr"] is None else f" ± {x['stderr']:.1f}")


def markdown_table(head: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    """Lines of a Markdown table, with an empty one at the end."""
    return ["| " + " | ".join(x) + " |" for x in (head, ["---"] * len(head), *rows)] + [""]


def markdown(main: Sequence[Run], greedy: Sequence[Run], sensitivity: Sequence[Run], base: str) -> str:
    """Readable tables. ``greedy`` has one run per run of ``main``, in the same order, or is empty."""
    out = ["# Summary of the experiments", "", "Totals at the end of the episode: mean over the seeds ± standard error. Lower regret is better. The conclusions hold for the abstract model.", ""]
    for r in main:
        out += [f"## {r.config.name}: {r.config.oracle.kind} oracle, seeds {r.seeds[0]}-{r.seeds[-1]}, {r.config.instance.n_rounds} rounds", ""]
        rows = []
        for n in r.learners:
            other = n not in (base, REFERENCE)
            cells = [compare(r, m, n, base) for m in ("pseudo_regret", "per_round_regret")] if other else []
            rows.append([n, *(_pm(_statistics(r.totals[m][n])) for m in METRICS), *(f"{_pm(c, True)} ({c['better']}/{c['n_seeds']})" for c in cells), *([] if other else ["", ""])])
        out += markdown_table(["learner", "reward", "trajectory regret", "per-round regret", f"trajectory, minus {base} (seeds won)", f"per-round, minus {base} (seeds won)"], rows)
        if r.optimality:
            o = r.optimality
            out += [f"Problems not proven optimal: {o['plans_not_proven']} of {o['plans']} plans, {o['comparisons_not_proven']} of {o['comparisons']} comparison plans.", ""]
    if greedy:
        out += ["## Greedy and exact oracle", "", "The two regrets have a different π*, so the oracles are compared by the reward.", ""]
        for a, b in zip(main, greedy, strict=True):
            check_same_experiment(a, b)
            out += [f"### {a.config.name} and {b.config.name}", ""]
            rows = [[n, _pm(_statistics(a.totals["reward"][n])), _pm(_statistics(b.totals["reward"][n])), _pm(_statistics(a.totals["reward"][n] - b.totals["reward"][n]), True)] for n in a.learners]
            out += markdown_table(["learner", f"reward, {a.config.oracle.kind}", f"reward, {b.config.oracle.kind}", "paired difference"], rows)
            for m, label in (("pseudo_regret", "trajectory regret"), ("per_round_regret", "per-round regret")):
                out += [f"Order by {label}, {a.config.oracle.kind}: {', '.join(ranking(a, m))}.", ""]
                changed = swaps(a, b, m)
                out += [f"- With {b.config.oracle.kind} {x['pair'][1]} comes before {x['pair'][0]}. {x['pair'][0]} minus {x['pair'][1]}: {_pm(x['a'], True)} with {a.config.oracle.kind}, {_pm(x['b'], True)} with {b.config.oracle.kind}." for x in changed] or [f"Same order with {b.config.oracle.kind}."]
                out.append("")
    if sensitivity:
        out += ["## Correlated clouds and delays", ""]
        for m, label in (("pseudo_regret", "Trajectory regret"), ("per_round_regret", "Per-round regret")):
            names = [n for n in sensitivity[0].learners if n != REFERENCE]
            out += [f"{label}, {sensitivity[0].config.oracle.kind} oracle.", ""]
            out += markdown_table(["run", "ρ", "δ_max", *names], [[r.config.name, f"{r.config.outcomes.cloud_correlation:g}", str(r.config.max_delay_rounds), *(_pm(_statistics(r.totals[m][n])) for n in names)] for r in sensitivity])
    return "\n".join(out)
