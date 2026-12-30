"""Tune the window W and the bonus ξ of the learners, on seeds that are not those of the results.

Example:
    uv run python scripts/tune_learners.py --configs configs/online/wide_*.yaml --processes 4

It writes tuning.csv (every setting and environment), seeds.csv (one value per seed) and
summary.json. It does not change any configuration file: the choice is up to you.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

from eosol.online.config import load_online_config
from eosol.online.regret import mean_and_stderr
from eosol.online.runner import run_experiment
from eosol.online.tuning import REGRETS, WINDOWS, XIS, choose, final_regrets, grid, tuning_config
from eosol.provenance import git_commit, git_dirty, package_versions


def _window(text: str) -> int | None:
    return None if text == "none" else int(text)


def _cell(x) -> str:
    return "" if x is None else f"{x:.6g}" if isinstance(x, float) else str(x)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--configs", required=True, type=Path, nargs="+", help="environments: all of them have the same weight in the mean")
    p.add_argument("--first-seed", type=int, default=1000)
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--windows", type=_window, nargs="+", default=list(WINDOWS), help="increasing, 'none' last")
    p.add_argument("--xis", type=float, nargs="+", default=list(XIS), help="increasing")
    p.add_argument("--processes", type=int, default=1)
    p.add_argument("--out", type=Path, default=Path("outputs/tuning"))
    args = p.parse_args()

    seeds, specs = range(args.first_seed, args.first_seed + args.seeds), grid(args.windows, args.xis)
    try:
        configs = [tuning_config(load_online_config(x), specs, seeds) for x in args.configs]
    except ValueError as e:
        p.error(str(e))
    names = [cfg.name for cfg in configs]
    if len(set(names)) != len(names):
        p.error(f"the environments must have different names: {names}")
    if (args.out / "summary.json").exists():
        p.error(f"{args.out} already holds a tuning: choose another folder with --out")

    values, wall = [], 0.0
    for cfg in configs:
        res = run_experiment(cfg, seeds, processes=args.processes)
        values.append(final_regrets(res))
        wall += res.wall_s
        print(f"{cfg.name}: {res.wall_s:.0f} s", file=sys.stderr)

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "tuning.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["environment", "learner", "kind", "window", "xi", *(f"{c}_{s}" for c in REGRETS for s in ("mean", "stderr"))])
        for name, v in zip(names, values):
            for x in specs:
                cells = [float(y) if y is not None else None for c in REGRETS for y in mean_and_stderr(v[c][x.label])]
                w.writerow([_cell(y) for y in (name, x.label, x.kind, "none" if x.window is None else x.window, getattr(x, "xi", None), *cells)])
    with (args.out / "seeds.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["environment", "learner", "seed", *REGRETS])
        w.writerows([name, x.label, s, *(_cell(float(v[c][x.label][n])) for c in REGRETS)] for name, v in zip(names, values) for x in specs for n, s in enumerate(seeds))

    families = {
        "ucb": [x for x in specs if x.kind == "ucb"],
        "thompson": [x for x in specs if x.kind == "thompson"],
        "ucb without window": [x for x in specs if x.kind == "ucb" and x.window is None],
    }
    choices = {k: {c: choose(x, [v[c] for v in values]) for c in REGRETS} for k, x in families.items() if x}
    summary = dict(
        criterion="smallest pseudo_regret, mean over seeds and environments", environments=names, seeds=list(seeds), wall_s=round(wall, 1),
        choices={k: {c: asdict(x) for c, x in both.items()} for k, both in choices.items()},
        git_commit=git_commit(), git_dirty=git_dirty(), versions=package_versions("numpy", "scipy", "eosol"),
    )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"trajectory regret, {args.seeds} seeds from {args.first_seed}: mean per environment, then mean ± standard error and excess over the best, paired by seed")
    print(f"{'learner':<18}" + "".join(f"{n[:16]:>18}" for n in names) + f"{'mean':>16}{'excess':>18}")
    for family, x in list(families.items())[:2]:
        c = choices[family]["pseudo_regret"]
        for spec in x:
            v = [e["pseudo_regret"][spec.label] for e in values]
            mean, err = mean_and_stderr(sum(v) / len(v))
            extra, extra_err = c.excess[spec.label]
            both = lambda a, b: f"{a:.1f}" + ("" if b is None else f" ± {b:.1f}")  # noqa: E731
            print(f"{spec.label:<18}" + "".join(f"{y.mean():>18.1f}" for y in v) + f"{both(mean, err):>16}{'best' if spec.label == c.best else both(extra, extra_err):>18}")
    for family, both in choices.items():
        c = both["pseudo_regret"]
        print(f"{family}: {c.best}; by the regret per round: {both['per_round_regret'].best}; with equal weight per environment: {c.best_equal_weight}")
        for k in c.edges:
            print(f"WARNING: {family}: {k} is at the edge of the grid, the best value may be outside")
    print(f"results: {args.out}")


if __name__ == "__main__":
    main()
