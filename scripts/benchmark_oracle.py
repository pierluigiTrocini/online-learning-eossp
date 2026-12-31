"""Compare the greedy oracle with the optimum on extracted instances (extract_instances.py).

Example:
    uv run python scripts/benchmark_oracle.py --instances outputs/instances/skysat_* --processes 3

Writes solves.csv (one row per problem), summary.csv, summary.md and meta.json.
The time limit is a real duration: other work on the computer may leave more rounds unproven.
Large rounds need more than 2 GB of memory per process.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from eosol.online.config import OnlineConfig, load_online_config
from eosol.online.oracle_benchmark import benchmark, collect_problems, markdown, summarize
from eosol.provenance import git_commit, git_dirty, package_versions


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows({k: f"{v:.9g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--instances", required=True, type=Path, nargs="+", help="folders written by extract_instances.py")
    p.add_argument("--learners-from", type=Path, default=Path("configs/online/wide_stationary.yaml"), help="experiment that describes the learners")
    p.add_argument("--learners", nargs="*", default=["ucb_window", "ts_window"], help="labels in that experiment; π* is always there")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rounds", type=int, default=3, help="early, central and late rounds: this many of each")
    p.add_argument("--time-limit", type=float, default=60.0, help="limit of the exact oracle per round [s]")
    p.add_argument("--processes", type=int, default=1)
    p.add_argument("--out", type=Path, default=Path("outputs/oracle_benchmark"))
    args = p.parse_args()

    try:
        source = load_online_config(args.learners_from)
        specs = [source.learner(x).model_dump() for x in args.learners]
        configs = [OnlineConfig.model_validate({**load_online_config(x / "experiment.yaml").model_dump(), "learners": specs}) for x in args.instances]
    except ValueError as e:
        p.error(str(e))
    args.out.mkdir(parents=True, exist_ok=True)
    c0 = time.perf_counter()
    problems = [x for cfg in configs for x in collect_problems(cfg, args.seed, args.rounds)]
    rows: dict[int, dict] = {}
    with ProcessPoolExecutor(args.processes, mp_context=multiprocessing.get_context("spawn")) as pool:
        # the largest first, so that no long one is left alone at the end
        order = sorted(range(len(problems)), key=lambda n: -len(problems[n].problem))
        jobs = {pool.submit(benchmark, problems[n], args.time_limit): n for n in order}
        for job in as_completed(jobs):
            rows[jobs[job]] = r = job.result()
            _write(args.out / "solves.csv", [rows[n] for n in sorted(rows)])  # what is done survives an interruption
            print(f"{len(rows)}/{len(problems)} {time.perf_counter() - c0:.0f} s: {r['instance']} {r['learner']} t={r['t']} {r['n_tasks']} tasks, "
                  f"{r['milp_s']:.1f} s, {'optimal' if r['proven'] else 'NOT PROVEN'}", file=sys.stderr, flush=True)
    done = [rows[n] for n in sorted(rows)]
    _write(args.out / "summary.csv", summarize(done, ("instance", "learner")))
    text = markdown(done, args.time_limit)
    (args.out / "summary.md").write_text(text, encoding="utf-8")
    meta = dict(
        git_commit=git_commit(), git_dirty=git_dirty(), versions=package_versions("numpy", "scipy", "eosol"), instances=[str(x) for x in args.instances],
        learners=specs, seed=args.seed, rounds=args.rounds, time_limit_s=args.time_limit, processes=args.processes, wall_s=round(time.perf_counter() - c0, 1),
    )
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(text)
    print(f"results: {args.out}")


if __name__ == "__main__":
    main()
