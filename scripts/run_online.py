"""Run an abstract experiment (no BSK-RL) and write tables and regret plot.

Example:
    uv run python scripts/run_online.py --config configs/online/synthetic_small.yaml --seeds 20 --processes 4

The completed seeds are kept in <out>/seeds: the same command with the same --out resumes an
interrupted experiment, and a larger --seeds computes only the new ones.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from eosol.online.cache import SeedCache
from eosol.online.config import load_online_config
from eosol.online.plots import plot_regret
from eosol.online.runner import run_experiment, write_results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--seeds", type=int, default=None, help="number of seeds (default: the config's)")
    p.add_argument("--first-seed", type=int, default=None)
    p.add_argument("--out", type=Path, default=None, help="folder (default: outputs/online/<name>-<date and time>)")
    p.add_argument("--save-instances", action="store_true", help="also write the instances (they can be regenerated from the seed)")
    p.add_argument("--processes", type=int, default=1, help="seeds run at the same time (the results do not depend on it)")
    args = p.parse_args()
    if args.processes < 1:
        p.error("--processes must be at least 1")

    cfg = load_online_config(args.config)
    first = cfg.first_seed if args.first_seed is None else args.first_seed
    seeds = range(first, first + (args.seeds or cfg.n_seeds))
    out = args.out or Path("outputs/online") / f"{cfg.name}-{datetime.now():%Y%m%d-%H%M%S}"
    try:
        cache = SeedCache(out / "seeds", cfg)
    except ValueError as e:
        p.error(str(e))
    res = run_experiment(
        cfg, seeds, out / "instances" if args.save_instances else None, lambda s: print(f"seed {s} done", file=sys.stderr),
        processes=args.processes, cache=cache,
    )
    if res.n_reused:
        print(f"{res.n_reused} seeds already completed, not computed again", file=sys.stderr)
    summary = write_results(res, out)
    plot_regret(res, out)

    print(f"{'learner':<18}{'reward':>16}{'regret':>16}{'pseudo-regret':>18}{'per-round regret':>20}")
    for name, s in summary["learners"].items():
        cells = [
            "-" if s[c] is None else f"{s[c]['mean']:.1f} ± {s[c]['stderr']:.1f}" if s[c]["stderr"] is not None else f"{s[c]['mean']:.1f}"
            for c in ("reward", "regret", "pseudo_regret", "per_round_regret")
        ]
        print(f"{name:<18}{cells[0]:>16}{cells[1]:>16}{cells[2]:>18}{cells[3]:>20}")
    ratio = summary["competition_ratio"]
    print(f"competition ratio: {ratio['instance']} (along π*: {ratio['along_reference']})")
    if ratio["warning"]:
        print(f"WARNING: competition ratio {ratio['warning']}", file=sys.stderr)
    if "optimality" in summary:
        o = summary["optimality"]
        print(f"not proven optimal: {o['plans_not_proven']} of {o['plans']} plans, {o['comparisons_not_proven']} of {o['comparisons']} comparison plans x*")
    exact = summary["exact"] or {}
    if "alpha" in exact:
        a = exact["alpha"]
        if a["n_rounds"]:
            print(f"α of the greedy oracle: min {a['min']:.4f}, mean {a['mean']:.4f} on {a['n_rounds']} rounds")
            print(f"DP bound per satellite: {exact['dp_over_exact']:.2f} times the optimum")
        if a["n_not_proven"]:
            print(f"{a['n_not_proven']} sampled rounds not proven optimal in time, left out of α (their ratio is at least {a['lower_bound_not_proven']:.4f})")
    for key, label in (("alpha_regret", "α-regret (A24)"), ("clairvoyant_regret", "regret against V*_H (A23)")):
        for name, s in exact.get(key, {}).items():
            print(f"{label:<27}{name:<18}{s['mean']:>10.2f}" + (f" ± {s['stderr']:.2f}" if s["stderr"] is not None else ""))
    print(f"times: {summary['timing']}")
    print(*(f"note: {n}" for n in summary["notes"]), sep="\n")
    print(f"results: {out}")


if __name__ == "__main__":
    main()
