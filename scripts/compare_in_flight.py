"""What does it cost to exclude the targets with an outcome in flight? (no BSK-RL)

Every learner and π* run twice on the same seeds: with the targets in flight excluded, the rule of
the project, and with them available. Rewards are compared, not regrets: π* changes with the rule.

Example:
    uv run python scripts/compare_in_flight.py --config configs/online/synthetic_full.yaml --jobs 8
"""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from eosol.core.learners import KnownTheta, make_learner
from eosol.core.milp import make_oracle
from eosol.online.config import OnlineConfig, load_online_config
from eosol.online.in_flight import Attempt, LostTargets, lost_targets
from eosol.online.regret import REFERENCE, mean_and_stderr
from eosol.online.runner import make_world, run_episode
from eosol.provenance import git_commit, git_dirty
from eosol.seeding import SeedManager

RULES = dict(excluded=False, allowed=True)  # rule → allow_in_flight
LOST = tuple(LostTargets.__dataclass_fields__)
VALUES = ("reward", "reward_controlled", "duplicates_per_round", "tasks_per_round", *LOST)


def run_one_seed(cfg: OnlineConfig, seed: int) -> list[dict]:
    """One row per learner and rule."""
    seeds, rows = SeedManager(seed), []
    w = make_world(cfg, seeds)
    for spec in (None, *cfg.learners):  # None: π*
        name = REFERENCE if spec is None else spec.label
        for rule, allow in RULES.items():
            attempts: list[Attempt] = []

            def record(problem, plan, controlled) -> None:
                p = problem.tasks
                for x in plan.task_ids:
                    n = problem.index[x]
                    o = w.outcomes.realize(x, int(problem.cell[n]), float(p.off_nadir_deg[n]), problem.t)
                    attempts.append(Attempt(problem.t, int(p.target[n]), bool(o.success), problem.t + w.delay(x) + 1))

            learner = KnownTheta(w.outcomes) if spec is None else make_learner(spec, cfg.outcomes, w.instance.meta.n_classes, seeds)
            out = run_episode(w.instance, w.outcomes, learner, make_oracle(cfg.oracle), delay=w.delay, emergency=w.emergency, on_plan=record, allow_in_flight=allow)
            rows.append(dict(
                seed=seed, learner=name, rule=rule, reward=sum(r.reward for r in out), reward_controlled=sum(r.reward for r in out if r.controlled),
                duplicates_per_round=float(np.mean([r.n_duplicates for r in out])), tasks_per_round=float(np.mean([r.n_tasks for r in out])),
                **asdict(lost_targets(w.instance, attempts)),
            ))
    return rows


def summarize(rows: list[dict]) -> dict:
    """Mean and standard error per learner and rule, and of the difference paired by seed."""
    def stats(x: np.ndarray) -> dict:
        mean, err = mean_and_stderr(x)
        return dict(mean=round(float(mean), 4), stderr=None if err is None else round(float(err), 4))

    out = {}
    for name in dict.fromkeys(r["learner"] for r in rows):
        x = {rule: {v: np.array([r[v] for r in rows if (r["learner"], r["rule"]) == (name, rule)], dtype=float) for v in VALUES} for rule in RULES}
        out[name] = {rule: {v: stats(a) for v, a in x[rule].items()} for rule in RULES}
        out[name]["excluded_minus_allowed"] = {v: stats(x["excluded"][v] - x["allowed"][v]) for v in VALUES}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=Path("configs/online/synthetic_full.yaml"))
    p.add_argument("--seeds", type=int, default=None, help="number of seeds (default: the config's)")
    p.add_argument("--jobs", type=int, default=4, help="processes; the results do not depend on it")
    p.add_argument("--out", type=Path, default=Path("outputs/in_flight"))
    args = p.parse_args()

    cfg = load_online_config(args.config)
    seeds = range(cfg.first_seed, cfg.first_seed + (args.seeds or cfg.n_seeds))
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [r for part in pool.map(run_one_seed, [cfg] * len(seeds), seeds) for r in part]
    summary = summarize(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "per_seed.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    meta = dict(config=cfg.model_dump(mode="json"), seeds=list(seeds), git_commit=git_commit(), git_dirty=git_dirty())
    (args.out / "summary.json").write_text(json.dumps(dict(meta=meta, learners=summary), indent=2, ensure_ascii=False), encoding="utf-8")

    def cell(s: dict) -> str:
        return f"{s['mean']:.1f}" + ("" if s["stderr"] is None else f" ± {s['stderr']:.1f}")

    print(f"{'learner':<18}{'reward, excluded':>18}{'allowed':>16}{'difference':>16}{'dup./round':>12}   lost targets per episode, excluded | allowed")
    for name, s in summary.items():
        e, a, d = s["excluded"], s["allowed"], s["excluded_minus_allowed"]
        lost = " | ".join(", ".join(f"{k} {x[k]['mean']:.1f}" for k in LOST) for x in (e, a))
        print(f"{name:<18}{cell(e['reward']):>18}{cell(a['reward']):>16}{cell(d['reward']):>16}{e['duplicates_per_round']['mean']:>5.2f} |{a['duplicates_per_round']['mean']:>5.2f}   {lost}")
    print(f"results: {args.out}")


if __name__ == "__main__":
    main()
