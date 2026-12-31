"""Run one episode from a scenario YAML and write its log.

Example:
    uv run python scripts/run_episode.py --config configs/scenarios/walker_4sat.yaml --seed 0
    uv run python scripts/run_episode.py --config configs/scenarios/skysat_dev_6sat.yaml --learner ucb_window
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eosol.config import load_config
from eosol.config.models import GreedySpec
from eosol.logging.episode_log import LogSink
from eosol.logging.events import EventSink
from eosol.online.config import load_online_config
from eosol.policies.plans import policy_label
from eosol.seeding import SeedManager
from eosol.sim.episode import run_episode
from eosol.sim.regret import load_reference


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--seed", type=int, default=None, help="master seed (default: the config's)")
    who = p.add_mutually_exclusive_group()
    who.add_argument("--policy", choices=["greedy", "random", "known_theta"], default="greedy", help="known_theta is π*")
    who.add_argument("--learner", default=None, help="label of a learner of --learners-from")
    p.add_argument("--learners-from", type=Path, default=Path("configs/online/wide_stationary.yaml"), help="abstract experiment that describes the learners")
    p.add_argument("--reference", action="store_true", help="first run π* on this scenario and seed, unless it already has: needed by the trajectory regret")
    p.add_argument("--references", type=Path, default=Path("runs/reference"), help="folder of the episodes of π*")
    p.add_argument("--load-state", type=Path, default=None, help="start from what a learner knew at the end of another episode")
    p.add_argument("--save-state", type=Path, default=None, help="file for what the learner knows at the end")
    p.add_argument("--rounds", type=int, default=None, help="override horizon.n_rounds")
    p.add_argument("--out", type=Path, default=None, help="run folder (default: runs/<name>-s<seed>-<policy>)")
    args = p.parse_args()

    try:
        policy = args.policy if args.learner is None else load_online_config(args.learners_from).learner(args.learner)
    except ValueError as e:
        p.error(str(e))
    cfg = load_config(args.config, seed=args.seed)
    if args.rounds is not None:
        cfg = cfg.model_copy(update={"horizon": cfg.horizon.model_copy(update={"n_rounds": args.rounds})})
    out = args.out or Path("runs") / f"{cfg.name}-s{cfg.seed}-{policy_label(policy)}"
    vizard_dir = out.parent / f"{out.name}-vizard" if cfg.viz.vizard else None
    if args.reference and policy != "known_theta" and load_reference(args.references, cfg, SeedManager(cfg.seed), GreedySpec()) is None:
        run_episode(cfg, EventSink(), policy="known_theta", references=args.references)
    summary = run_episode(cfg, LogSink(out), policy=policy, vizard_dir=vizard_dir, load_from=args.load_state, save_to=args.save_state, references=args.references)
    print(json.dumps(summary, indent=2))
    print(f"log: {out}")


if __name__ == "__main__":
    main()
