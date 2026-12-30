"""Measure scenarios before an experiment: competition, tasks per round, observations per class.

Example:
    uv run python scripts/measure_scenario.py --configs configs/online/wide_*.yaml --processes 4
"""

from __future__ import annotations

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from eosol.online.config import load_online_config
from eosol.online.scenario import ENOUGH, measure_seed, summarize_measures

ROWS = (
    ("competition", "competition ratio (instance)", "{:.2f}"),
    ("competition_along_reference", "competition ratio along π*", "{:.2f}"),
    ("images_per_round", "images per round", "{:.0f}"),
    ("tasks_mean", "tasks per round, mean", "{:.0f}"),
    ("tasks_max", "tasks per round, max", "{:.0f}"),
    ("observations", "observations per class and window", "{:.1f}"),
    ("observed_enough", f"classes with at least {ENOUGH}", "{:.1%}"),
    ("never_observed", "classes with none", "{:.1%}"),
    ("milp_mean_s", "MILP, mean [s]", "{:.2f}"),
    ("milp_max_s", "MILP, max [s]", "{:.2f}"),
    ("milp_proven", "MILP, proven optimal", "{}"),
    ("greedy_mean", "greedy / MILP, mean", "{:.3f}"),
    ("greedy_min", "greedy / MILP, min", "{:.3f}"),
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--configs", required=True, type=Path, nargs="+")
    p.add_argument("--learner", default="ucb_window", help="label of the learner that is measured")
    p.add_argument("--window", type=int, default=40, help="rounds in which the observations are counted")
    p.add_argument("--first-seed", type=int, default=1000, help="default: the tuning seeds, not those of the results")
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--milp-rounds", type=int, default=3, help="rounds per seed also solved exactly; 0 = none")
    p.add_argument("--processes", type=int, default=1, help="the times of the MILP grow when many run together")
    args = p.parse_args()

    configs = [load_online_config(x) for x in args.configs]
    with ProcessPoolExecutor(args.processes, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [[pool.submit(measure_seed, cfg, args.first_seed + n, args.learner, args.window, args.milp_rounds) for n in range(args.seeds)] for cfg in configs]
        results = [summarize_measures([j.result() for j in row]) for row in jobs]
    print(f"{args.learner}, window of {args.window} rounds, seeds {args.first_seed}-{args.first_seed + args.seeds - 1}")
    print(f"{'':<36}" + "".join(f"{cfg.name:>18}" for cfg in configs))
    for key, label, form in ROWS:
        if key in results[0]:
            print(f"{label:<36}" + "".join(f"{form.format(r[key]):>18}" for r in results))


if __name__ == "__main__":
    main()
