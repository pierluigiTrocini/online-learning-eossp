"""Run one episode from a scenario YAML and write its log.

Example:
    uv run python scripts/run_episode.py --config configs/scenarios/walker_4sat.yaml --seed 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eosol.config import load_config
from eosol.logging.episode_log import LogSink
from eosol.sim.episode import run_episode


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--seed", type=int, default=None, help="master seed (default: the config's)")
    p.add_argument("--policy", choices=["greedy", "random"], default="greedy")
    p.add_argument("--rounds", type=int, default=None, help="override horizon.n_rounds")
    p.add_argument("--out", type=Path, default=None, help="run folder (default: runs/<name>-s<seed>-<policy>)")
    args = p.parse_args()

    cfg = load_config(args.config, seed=args.seed)
    if args.rounds is not None:
        cfg = cfg.model_copy(update={"horizon": cfg.horizon.model_copy(update={"n_rounds": args.rounds})})
    out = args.out or Path("runs") / f"{cfg.name}-s{cfg.seed}-{args.policy}"
    vizard_dir = out.parent / f"{out.name}-vizard" if cfg.viz.vizard else None
    summary = run_episode(cfg, LogSink(out), policy_name=args.policy, vizard_dir=vizard_dir)
    print(json.dumps(summary, indent=2))
    print(f"log: {out}")


if __name__ == "__main__":
    main()
