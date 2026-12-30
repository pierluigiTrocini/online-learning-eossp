"""Run the variants of some environments: correlated clouds and different delays.

Example:
    uv run python scripts/run_sensitivity.py --configs configs/online/wide_*.yaml --processes 4

One folder per variant, as run_online.py writes it. The same command resumes an interrupted run.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from eosol.online.cache import SeedCache
from eosol.online.config import load_online_config
from eosol.online.plots import plot_regret
from eosol.online.runner import run_experiment, write_results
from eosol.online.sensitivity import CORRELATIONS, DELAYS, variants


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--configs", required=True, type=Path, nargs="+")
    p.add_argument("--correlations", type=float, nargs="*", default=list(CORRELATIONS), help="ρ of the clouds")
    p.add_argument("--delays", type=int, nargs="*", default=list(DELAYS), help="δ_max in rounds")
    p.add_argument("--seeds", type=int, default=None, help="number of seeds (default: the config's)")
    p.add_argument("--processes", type=int, default=1)
    p.add_argument("--out", type=Path, default=Path("outputs/main/sensitivity"))
    args = p.parse_args()

    try:
        runs = [x for path in args.configs for x in variants(load_online_config(path), args.correlations, args.delays)]
        caches = [SeedCache(args.out / cfg.name / "seeds", cfg) for cfg in runs]
    except ValueError as e:
        p.error(str(e))
    for cfg, cache in zip(runs, caches):
        seeds = range(cfg.first_seed, cfg.first_seed + (args.seeds or cfg.n_seeds))
        res = run_experiment(cfg, seeds, processes=args.processes, cache=cache)
        write_results(res, args.out / cfg.name)
        plot_regret(res, args.out / cfg.name)
        print(f"{cfg.name}: {res.wall_s:.0f} s, {res.n_reused} of {len(res.seeds)} seeds already completed", file=sys.stderr)
    print(f"results: {args.out}")


if __name__ == "__main__":
    main()
